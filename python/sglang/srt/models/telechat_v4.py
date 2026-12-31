"""TeleChat-V4 MLA inference with MindFormers residuals and hash routing."""

from copy import copy

import torch

from sglang.srt.layers.dp_attention import dp_gather_replicate, get_global_dp_buffer_len
from sglang.srt.layers.layer_boundary import MHCState
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.telechat_hc import TeleChatHC, TeleChatHCHead
from sglang.srt.model_loader.telechat_weights import iter_checked_telechat_weights
from sglang.srt.models.deepseek_nextn import (
    DeepseekModelNextN,
    DeepseekV3ForCausalLMNextN,
)
from sglang.srt.models.xing4_0 import (
    Xing4_0DecoderLayer,
    Xing4_0ForCausalLM,
    Xing4_0Model,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu


class TeleChatV4DecoderLayer(Xing4_0DecoderLayer):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if getattr(config, "telechat_fp32_rope", False) and is_npu():
            from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
                is_mla_preprocess_enabled,
            )
            from sglang.srt.layers.telechat_rope import TeleChatRotary

            self.self_attn.telechat_rotary = TeleChatRotary(
                config, mlapo=is_mla_preprocess_enabled()
            )

        if getattr(config, "telechat_tp8_reference", False):
            p = get_parallel()
            if (config.telechat_tp8_reference is not True or not is_npu()
                    or p.tp_size != 8 or p.moe_tp_size != 8 or p.attn_tp_size != 8
                    or p.pp_group.world_size != 1 or self.self_attn.quant_config is not None
                    or config.num_hidden_layers != 8 or config.num_hash_layers != 3
                    or not config.enable_cmhc or not config.enable_hc_head
                    or config.hidden_act != "situ" or config.scoring_func != "sigmoid"
                    or config.hc_mult != 4 or self.n != 4 or kwargs.get("is_nextn", False)):
                raise ValueError("Xing4 BF16 comparison requires 8L C-mHC, NPU TP8 EP1, no MTP")
            self.forward = self._forward_tp8

    def _forward_tp8(
        self, positions, hidden_states, forward_batch, zero_allocator,
        prev_topk_indices=None, input_ids_global=None,
    ):
        from sglang.srt.layers import telechat_tp8_attention, telechat_tp8_moe
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        # Keep the ordinary SGLang TP communication and C-mHC stage boundaries.
        x = self.attn_boundary.prepare(hidden_states, forward_batch)
        try:
            x = telechat_tp8_attention.forward(self.self_attn, positions, x, forward_batch)
        finally:
            get_attn_tp_context().clear_attn_inputs()
        x = self.attn_boundary.finish(x, forward_batch)
        x = self.ffn_boundary.prepare(x, forward_batch)
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            x = telechat_tp8_moe.forward(self.mlp, x, forward_batch, input_ids_global)
        return ffn_exit.finish(x), None

    def _make_mhc(self, config, layer_id):
        self.attn_hc = TeleChatHC(config, layer_id)
        self.ffn_hc = TeleChatHC(config, layer_id)
        # Contract once on the last PP rank, after both sublayers. The update
        # itself has no parameters: each read supplies its own mixing matrix.
        return MHCState(
            hc_mult=self.n,
            hc_attn_pre=self.attn_hc.hc_pre,
            hc_ffn_pre=self.ffn_hc.hc_pre,
            hc_post=self.attn_hc.hc_post,
            is_last_layer=False,
        ).residual_ops()


class TeleChatV4Model(Xing4_0Model):
    decoder_layer_cls = TeleChatV4DecoderLayer

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.hc_head = (
            TeleChatHCHead(config)
            if config.enable_hc_head and self.pp_group.is_last_rank
            else None
        )
        self.needs_hash_ids = any(
            self.decoder_layer_cls._config_is_layer_sparse(config, i)
            for i in range(
                self.start_layer, min(self.end_layer, config.num_hash_layers)
            )
        )

    def _hash_input_ids(self, input_ids, forward_batch):
        if not self.needs_hash_ids:
            return None
        if input_ids is None:
            input_ids = forward_batch.input_ids
        if input_ids is None:
            raise ValueError("TeleChat hash routing needs the original token IDs")
        # The FFN sees gathered rows under DP attention without EP all-to-all.
        # Gather IDs once per forward, preserving the scheduler's padding.
        if get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none():
            ids = input_ids.new_empty((get_global_dp_buffer_len(), 1))
            dp_gather_replicate(ids, input_ids[:, None].clone(), forward_batch)
            return ids.squeeze(-1)
        ids = getattr(forward_batch, "input_ids_global", None)
        return input_ids if ids is None else ids

    def _final_norm(self, hidden_states, forward_batch):
        if self.config.hc_mult == 1:
            return super()._final_norm(hidden_states, forward_batch)
        return _hc_final_norm(
            hidden_states, forward_batch, self.config, self.hc_head, self.norm
        )


def _hc_final_norm(hidden_states, forward_batch, config, hc_head, norm):
    # The final FFN has already applied hc_post. Release the *same* tensor
    # from the residual stream before reducing its feature dimension.
    hidden_states = residual_batch.take_output(hidden_states, forward_batch)
    if forward_batch.forward_mode.is_idle():
        return hidden_states.new_empty(
            (hidden_states.shape[0], config.hidden_size),
            dtype=norm.weight.dtype,
        )
    streams = hidden_states.reshape(
        hidden_states.shape[0], config.hc_mult, config.hidden_size
    )
    if hc_head is not None:
        return norm(hc_head(streams))
    # PyNative keeps the uncontracted residual in FP32 in unfused mode.
    # Round only after the final RMSNorm in that case.
    mean = streams.mean(dim=1)
    if mean.dtype == norm.weight.dtype:
        return norm(mean)
    inv_rms = (
        mean.float().square().mean(-1, keepdim=True) + config.rms_norm_eps
    ).rsqrt()
    return (mean * inv_rms * norm.weight.float()).to(norm.weight.dtype)


class TeleChatV4ForCausalLM(Xing4_0ForCausalLM):
    model_cls = TeleChatV4Model
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    @torch.no_grad()
    def load_weights(self, weights):
        self.do_load_weights(iter_checked_telechat_weights(self, weights))
        self._telechat_loaded = True


class TeleChatV4NextNDecoderLayer(TeleChatV4DecoderLayer):
    def _make_mhc(self, config, layer_id):
        # Only HC uses the global layer number. KV and loader indices stay local.
        return super()._make_mhc(config, config.num_hidden_layers + layer_id)


class TeleChatV4HCNextNModel(DeepseekModelNextN):
    """Expand the projected E/H pair inside MTP, then reduce before its RMSNorm."""

    decoder_layer_cls = TeleChatV4NextNDecoderLayer

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.decoder.hc_head = TeleChatHCHead(config) if config.enable_hc_head else None

    def _final_norm(self, hidden_states, forward_batch):
        return _hc_final_norm(
            hidden_states,
            forward_batch,
            self.decoder.config,
            self.decoder.hc_head,
            self.shared_head.norm,
        )


class TeleChatV4ForCausalLMNextN(DeepseekV3ForCausalLMNextN):
    """One regular MLA/MoE draft layer, with no token-to-expert table."""

    def __init__(self, config, quant_config=None, prefix=""):
        config = copy(config)
        config.num_hash_layers = 0
        config.first_k_dense_replace = 0
        if config.mtp_enable_hyper_connections:
            if config.hc_mult <= 1:
                raise ValueError("TeleChat MTP with HC requires multiple streams")
            self.model_cls = TeleChatV4HCNextNModel
        super().__init__(config, quant_config, prefix)

    def load_weights(self, weights):
        self.do_load_weights(
            iter_checked_telechat_weights(self, weights, is_nextn=True), is_nextn=True
        )
        self._telechat_loaded = True


EntryClass = [TeleChatV4ForCausalLM, TeleChatV4ForCausalLMNextN]
