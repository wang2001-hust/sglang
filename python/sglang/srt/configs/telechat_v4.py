"""TeleChat-V4 configurations exported from the MindFormers MLA recipes."""

import math
from dataclasses import dataclass
from typing import Optional

from sglang.srt.configs.xing4_0 import Xing4_0Config


@dataclass(kw_only=True)
class TeleChatV4Config(Xing4_0Config):
    """The full-context MLA variant uses a shared latent KV, not a CSA cache."""

    model_type: str = "telechat_v4"
    architectures: Optional[list[str]] = None
    experimental_attention_variant: Optional[str] = "mla"
    num_hash_layers: int = 3
    moe_shared_expert_intermediate_size: Optional[int] = None
    router_fp32: bool = True
    scoring_func: str = "sqrtsoftplus"
    moe_router_enable_expert_bias: bool = True
    enable_hyper_connections: bool = True
    enable_hc_head: Optional[bool] = None
    enable_cmhc: bool = False
    cmhc_gamma: float = 1.0
    cmhc_gamma_num_layers: int = 2
    hc_sinkhorn_clamp: Optional[list[float]] = None
    mhc_megatron_compatibility: bool = False
    use_fused_mhc: bool = False
    use_fused_mhc_head: bool = False
    telechat_fp32_rope: bool = False
    # Opt-in single-request NPU eager comparison with MindFormers PyNative.
    telechat_tp8_reference: bool = False
    mtp_enable_hyper_connections: bool = False
    swiglu_limit: Optional[float] = None
    telechat_hidden_act: Optional[str] = None
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    use_fused_situ_glu: bool = False
    # Do not inherit the V4 hybrid indexer defaults for ordinary MLA.
    index_topk: Optional[int] = None

    def __post_init__(self, **kwargs):
        # Transformers 5 exposes rope_scaling as a property. The inherited
        # dataclass may pass that descriptor as the default on construction
        # without an explicit RoPE config (including to_diff_dict).
        if isinstance(self.rope_scaling, property):
            self.rope_scaling = None
        self.architectures = self.architectures or ["TeleChatV4ForCausalLM"]
        if isinstance(self.architectures, str):
            self.architectures = [self.architectures]
        self.num_hash_layers = kwargs.pop("moe_n_hash_layers", self.num_hash_layers)
        self.scoring_func = kwargs.pop("moe_router_score_function", self.scoring_func)
        self.hc_mult = kwargs.pop("num_residual_streams", self.hc_mult)
        self.hc_sinkhorn_iters = kwargs.pop(
            "mhc_sinkhorn_iterations", self.hc_sinkhorn_iters
        )
        self.hc_eps = kwargs.pop("mhc_layernorm_epsilon", self.hc_eps)
        self.rope_interleave = kwargs.pop("rotary_interleaved", self.rope_interleave)
        self.telechat_hidden_act = self.telechat_hidden_act or self.hidden_act
        if self.telechat_hidden_act == "situ":
            # The training activation also selects the FC1 checkpoint layout.
            # Never interpret a contiguous gate|up tensor as clipped SwiGLU.
            self.hidden_act = "situ"
            self.swiglu_limit = None
            for beta in (self.activation_situ_beta, self.activation_situ_linear_beta):
                if (
                    type(beta) not in (float, int)
                    or not math.isfinite(beta)
                    or beta <= 0
                ):
                    raise ValueError("SiTU-GLU beta values must be positive and finite")
            if not isinstance(self.use_fused_situ_glu, bool):
                raise ValueError("use_fused_situ_glu must be a boolean")
        elif self.hidden_act == "situ":
            raise ValueError("SiTU-GLU conflicts with telechat_hidden_act")
        elif self.hidden_act in ("fusedswiglu", "swiglu"):
            self.hidden_act = "silu"
            if self.swiglu_limit is None:
                self.swiglu_limit = 10.0
        if self.experimental_attention_variant not in (None, "mla"):
            raise ValueError(
                "TeleChatV4 requires ordinary MLA. A hybrid CSA/DSA checkpoint "
                "cannot use the TeleChat MLA cache or projections."
            )
        self.index_topk = None
        if not self.enable_hyper_connections:
            self.hc_mult = 1
        if self.enable_hc_head is None:
            self.enable_hc_head = self.hc_mult > 1
        if (self.enable_hc_head or self.enable_cmhc) and self.hc_mult <= 1:
            raise ValueError("HC head and C-mHC require multiple residual streams")
        if self.enable_cmhc and self.hc_sinkhorn_clamp is not None:
            raise ValueError("C-mHC does not use hc_sinkhorn_clamp")
        if (
            not self.n_routed_experts
            or not 0 < self.num_experts_per_tok <= self.n_routed_experts
        ):
            raise ValueError("TeleChatV4 requires valid routed experts and top-k")
        if self.scoring_func not in ("sigmoid", "sqrtsoftplus"):
            raise ValueError(
                f"Unsupported TeleChat scoring function: {self.scoring_func}"
            )
        self.n_group = self.n_group or 1
        self.topk_group = self.topk_group or self.n_group
        if self.scoring_func == "sqrtsoftplus" and self.n_group > self.topk_group:
            raise ValueError("Grouped sqrtsoftplus routing is unsupported")
        if not self.moe_router_enable_expert_bias:
            self.topk_method = "greedy"
        if self.moe_shared_expert_intermediate_size is None:
            self.moe_shared_expert_intermediate_size = self.moe_intermediate_size * (
                self.n_shared_experts or 0
            )
        super().__post_init__(**kwargs)
