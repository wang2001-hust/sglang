"""Strict, rank-local source iterator for the existing SGLang TeleChat loader."""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import re
import time
from pathlib import Path

import numpy as np

from x4_layout import E, EP, F, H, array_hash, digest, require, write
from x4_weights import FullBank, owned_keys

EXPERT = re.compile(r"\.experts\.(\d+)\.")
RAW = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight")


@contextmanager
def draft_scope(info):
    """Same singleton PP scope as SGLang draft_pp_context, using existing groups only."""
    from sglang.srt.distributed.parallel_state import get_self_pp_group, patch_pipeline_parallel_group
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    pp, tp, ep = p.pp_group, p.tp_group, p.moe_ep_group
    draft = get_self_pp_group()
    require(info["stage"]+1 == info["pp"] and pp.is_last_rank
            and pp.world_size == info["physical_pp"] and draft.world_size == 1
            and list(draft.ranks) == [info["physical_rank"]], "NextN stage placement")
    with patch_pipeline_parallel_group(draft):
        require(p.pp_group is draft and p.pp_size == 1 and p.pp_rank == 0
                and p.tp_group is tp and p.moe_ep_group is ep, "NextN TP/EP changed")
        yield draft
    require(p.pp_group is pp and p.tp_group is tp and p.moe_ep_group is ep,
            "target groups not restored")


def project_name(name, shift):
    """Checkpoint uses absolute layer numbers. Engine KV IDs are wave-local."""
    if not name.startswith("layers."):
        return name
    _, index, suffix = name.split(".", 2)
    i = int(index) - shift
    require(i >= 0, ("bad wave source", index, shift))
    return f"layers.{i}.{suffix}"


def absolute_name(name, shift):
    return re.sub(r"^model\.layers\.(\d+)\.", lambda m: f"model.layers.{int(m[1])+shift}.", name)


def local_keys(bank, info):
    """Shadow embedding/head are needed solely by the segmented Engine scheduler."""
    actual = owned_keys(bank, info, False)
    physical = dict(info, stage=info["physical_stage"], pp=info["physical_pp"])
    with_shadow = owned_keys(bank, physical, False)
    require(actual <= with_shadow, "physical stages lost logical keys")
    roots = with_shadow - actual
    require(roots <= {"embed.weight", "head.weight", "norm.weight", "hc_head_scale",
                      "hc_head_base", "hc_head_fn"}, ("unexpected scheduler key", roots))
    require(not roots or info["segmented"], "unnecessary scheduler keys")
    return actual, roots


def is_owned(name, bounds):
    m = EXPERT.search(name)
    return not m or bounds[0] <= int(m[1]) < bounds[1]


class Samples:
    """Compare both packed matrices of every local expert with source BF16 rows.

    The identical bit-pattern samples are reported as expanded FP32 to match the
    independent MindFormers loading evidence. No cross-framework inputs are read.
    """

    def __init__(self, info):
        self.info = info
        self.raw = {}

    def add(self, key, value):
        m = RAW.fullmatch(key)
        if not m:
            return
        layer, expert, matrix = map(int, m.groups())
        rows = {1: [0], 3: [0, F-1], 2: [0, H//2, H-1]}[matrix]
        target = layer, expert, matrix
        require(target not in self.raw and value.dtype == np.dtype("<u2"), ("bad sample", key))
        self.raw[target] = value[rows].copy()

    def expected(self):
        first, end = self.info["experts"]
        require(len(self.raw) == len(self.info["layers"])*(end-first)*3, "missing expert samples")
        result = {}
        for i in self.info["layers"]:
            for key, matrices in (("weight1", (1, 3)), ("weight2", (2,))):
                hashes = []
                for j in range(first, end):
                    x = np.concatenate([self.raw[i, j, m] for m in matrices], axis=0)
                    hashes.append(array_hash(x.astype("<u4") << 16))
                result[f"{i}.{key}"] = hashes
        return result


def device_samples(model, info, shift):
    import torch
    result = {}
    for i in info["layers"]:
        layer = model.layers[i-shift]
        require(bool(layer.mlp.is_hash) == (i < 3), ("wrong hash branch", i))
        experts = layer.mlp.experts
        for key, x, shape in (
            ("weight1", experts.w13_weight, (E//EP, 2*F, H)),
            ("weight2", experts.w2_weight, (E//EP, H, F)),
        ):
            require(tuple(x.shape) == shape and x.dtype == torch.bfloat16, ("bad expert shard", i, key))
            ix = torch.tensor([0, x.size(1)//2, x.size(1)-1], device=x.device)
            rows = x.detach().index_select(1, ix).float().cpu().numpy()
            require(np.isfinite(rows).all(), ("nonfinite expert samples", i, key))
            result[f"{i}.{key}"] = [array_hash(v) for v in rows]
    return result


def install_loader(cap):
    """Preserve native split/fuse logic, parameter loaders, and post-processing.

    _required_keys expands each packed expert bank to all 384 global experts.
    Here the full source is validated first. During load only, restrict that
    expansion to the native EP owner, and require exact local converted coverage.
    Host reads and H2D submissions are serial to bound peak host memory.
    """
    import torch
    import sglang.srt.model_loader.telechat_weights as tw
    import sglang.srt.models.deepseek_common.deepseek_weight_loader as dw
    lm, info = cap.lm, cap.info
    load = lm.load_weights
    require(not getattr(lm, "_telechat_loaded", False) and lm.quant_config is None
            and lm.num_fused_shared_experts == 0, "need cold, unquantized, separate experts")
    first, end = info["experts"]
    orig_required = tw._required_keys
    orig_async = getattr(dw, "should_async_load", None)

    def local_required(model, is_nextn):
        require(model is lm and not is_nextn, "unexpected draft or second model")
        for key in orig_required(model, is_nextn):
            if is_owned(key, (first, end)):
                yield key

    def cold_load(weights):
        require(not getattr(lm, "_telechat_loaded", False), "unexpected online reload")
        start = time.monotonic()
        bank = FullBank(cap.config["model"], cap.config["manifest"], info["reduced"])
        require(bank.metadata == cap.config["metadata"], "worker checkpoint metadata")
        actual, shadow = local_keys(bank, info)
        keys = actual | shadow
        samples = Samples(info)
        mapped = set()
        expected = set(local_required(lm, False))
        require(sum(bool(EXPERT.search(name)) for name in expected)
                == len(info["layers"])*3*(end-first), "expert ownership")
        read_bytes = 0

        def tensors():
            nonlocal read_bytes
            # FullBank.keys is ordered by file number and safetensors byte offset.
            for key, (_, _, shape, _, kind) in bank.keys.items():
                if key not in keys:
                    continue
                value = bank.read(key, raw=kind == "BF16")
                samples.add(key, value)
                read_bytes += value.nbytes
                if kind == "BF16":
                    tensor = torch.from_numpy(value.view("<i2")).view(torch.bfloat16)
                else:
                    tensor = torch.from_numpy(value)
                require(tuple(tensor.shape) == shape and tensor.device.type == "cpu",
                        ("unexpected source", key))
                yield project_name(key, cap.shift), tensor
                if len(bank.used) % 300 == 0:
                    print("SG_LOAD", info["rank"], len(bank.used), "/", len(keys),
                          round(read_bytes / (1 << 30), 2), "GiB", flush=True)

        def checked(model, source, *, is_nextn=False):
            require(model is lm and not is_nextn, "unexpected loader consumer")
            for name, t in orig_checked(model, source, is_nextn=False):
                require(name in expected and name not in mapped, ("extra or duplicate mapping", name))
                mapped.add(name)
                yield name, t

        # The registered model imports this iterator by name. Restrict the
        # modification to its current Python worker and restore it on all exits.
        module = inspect.getmodule(type(lm))
        orig_checked = module.iter_checked_telechat_weights
        require(orig_checked is tw.iter_checked_telechat_weights, "unknown conversion entrypoint")
        try:
            tw._required_keys = local_required
            module.iter_checked_telechat_weights = checked
            if orig_async is not None:
                dw.should_async_load = lambda tensor: False
            # Do not enumerate the default full-file iterator on every rank.
            loaded = load(tensors())
        finally:
            tw._required_keys = orig_required
            module.iter_checked_telechat_weights = orig_checked
            if orig_async is not None:
                dw.should_async_load = orig_async
        require(lm._telechat_loaded and bank.used == keys and mapped == expected,
                ("incomplete local load", len(bank.used), len(keys), sorted(expected-mapped)[:5]))
        cap.source_samples = samples.expected()
        if cap.mtp:
            from x4_sg_mtp import load_draft
            actual = owned_keys(bank, info, True)
            draft_keys = actual-keys
            keys |= draft_keys
            read_bytes += load_draft(cap, bank, draft_keys)
            require(bank.used == keys, "incomplete NextN source coverage")
        torch.npu.synchronize()
        bank.validate_unchanged()
        cap.num_tensors = len(actual)
        write(cap.path / "source_digests.json", {k: bank.digests[k] for k in sorted(actual)})
        write(cap.path / "load.json", dict(
            rank=info["rank"], metadata=bank.metadata, layers=info["layers"],
            experts=info["experts"], read_bytes=read_bytes, consumed=len(keys),
            mapped=len(mapped), num_tensors=len(actual), layer_shift=cap.shift,
            nextn=cap.draft_info if cap.mtp else None,
            source_sha256=digest((cap.path/"source_digests.json").read_bytes()),
            scheduler_only={k: bank.digests[k] for k in sorted(shadow)},
            elapsed_s=time.monotonic()-start, iterator="FullBank",
            converter=orig_checked.__qualname__, serial_h2d=orig_async is not None,
            files={str(f): digest(Path(f).read_bytes()) for f in (
                inspect.getfile(type(lm)), tw.__file__, dw.__file__, inspect.getfile(FullBank))}))
        print("SG_LOAD_OK", info["rank"], len(keys), read_bytes, flush=True)
        return loaded

    lm.load_weights = cold_load
