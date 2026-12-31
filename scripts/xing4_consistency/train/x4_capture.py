"""Observe the real EP dispatcher, six-expert GMM cells, MC2 and layer boundaries."""
import functools
import hashlib

import numpy as np
import mindspore as ms

from x4_layout import TP, EP, E, K, H, V, MULT, ENVELOPE, require, array_hash, write
from x4_bind import local


class BankView:
    """Delegate to the real GroupedMLP with only the current two weights bound."""

    def __init__(self, cell, w1, w2):
        self.cell = cell
        self.weight1 = w1
        self.weight2 = w2

    def __getattr__(self, name):
        return getattr(self.cell, name)


def observe_slots(capture, i, inputs, outputs):
    """Fingerprint the exact BF16 row before and after its expert, including signed zero."""
    for field, value in (("in", inputs), ("out", outputs)):
        require(value.dtype == ms.bfloat16 and value.ndim == 2 and value.shape[1] == H,
                ("GMM boundary", i, field, value.shape, value.dtype))
        key = f"gmm_{field}_{i}"
        sample = local(value).astype(ms.float32).asnumpy()
        require(key not in capture.data and np.isfinite(sample).all() and
                not np.any(sample.view("<u4") & 0xffff), ("BF16 payload", key))
        bits = np.ascontiguousarray((sample.view("<u4") >> 16).astype("<u2"))
        proof = b"".join(hashlib.sha256(row).digest() for row in bits)
        capture.data[key] = np.frombuffer(proof, dtype=np.uint8).reshape(-1, 32).copy()
        capture.comm[i][key] = array_hash(capture.data[key])


def tile_six(cell, capture, i):
    """Use 16 native six-expert GMM calls per EP4 owner after real all-to-all."""
    forward = type(cell).experts_forward

    def tiled(rows, cumulative):
        ends = cumulative.asnumpy().reshape(-1).astype(np.int64)
        if (ends.size != E // capture.info['ep'] or rows.shape != (int(ends[-1]), H)
                or np.any(np.diff(ends, prepend=0) < K)):
            raise ValueError(("unexpected expert rows", i, rows.shape))
        first = capture.info["experts"][0]
        parts, blocks = [], []
        w1, w2 = local(cell.weight1), local(cell.weight2)
        begin = 0
        for a in range(0, E//capture.info['ep'], 6):
            b = a + 6
            stop = int(ends[b-1])
            view = BankView(cell, w1[a:b], w2[a:b])
            counts = ends[a:b] - begin
            part = forward(view, rows[begin:stop], ms.Tensor(counts, ms.int64))
            if part.shape != (stop - begin, H) or part.dtype != ms.bfloat16:
                raise ValueError(("GMM tile", i, a, part.shape, part.dtype))
            parts.append(part)
            blocks.append(dict(owner64=(first+a)//6, experts=[first+a, first+b],
                               first=begin, end=stop, ends=counts.tolist()))
            begin = stop
        capture.comm[i]["blocks"] = blocks
        combined = ms.ops.concat(parts, axis=0)
        observe_slots(capture, i, rows, combined)
        return combined
    object.__setattr__(cell, "experts_forward", tiled)


def watch_mc2(cell, tag, book, path):
    """Observe native calls including layout. No substitution of outputs."""
    original = cell._mc2_forward

    def observe(x, w):
        value = original(x, w)
        sample = value.astype(ms.float32).asnumpy().copy()
        where = np.flatnonzero(~np.isfinite(sample))
        rec = dict(tag=tag, input=list(x.shape), weight=list(local(w).shape),
                   input_contiguous=bool(x.is_contiguous()),
                   weight_contiguous=bool(local(w).is_contiguous()),
                   result=list(value.shape), sha256=array_hash(sample),
                   nonfinite=len(where))
        book.append(rec)
        if len(where):
            for name, inp in (("x", x), ("w", local(w))):
                view = inp.astype(ms.float32).asnumpy().copy()
                rec[name] = dict(sha256=array_hash(view), nonfinite=int((~np.isfinite(view)).sum()))
            write(path, book)
            raise FloatingPointError(rec)
        return value
    object.__setattr__(cell, "_mc2_forward", observe)


class Capture:
    def __init__(self, info):
        self.info = info
        self.rows = ENVELOPE // TP
        self.calls = []
        self.reset()

    def reset(self):
        self.raw = {}
        self.data = {}
        self.comm = {}
        self.calls.clear()
        self.heads = []
        self.loss_calls = []

    def save(self, key, x, rows=None, integer=False):
        if isinstance(x, (tuple, list)):
            x = x[0]
        require(key not in self.data, ("duplicate capture", key))
        if key.startswith(("post_attn_", "layer_")):
            require(tuple(x.shape) == (self.rows, 1, MULT*H) and x.dtype == ms.bfloat16,
                    ("fused CMHC post residual", key, x.shape, x.dtype))
        self.raw[key] = dict(shape=list(x.shape), dtype=str(x.dtype))
        x = local(x).astype(ms.int32 if integer else ms.float32).asnumpy()
        if not np.isfinite(x).all():
            idx = tuple(np.argwhere(~np.isfinite(x))[0])
            raise FloatingPointError((key, x.shape, idx, int((~np.isfinite(x)).sum())))
        self.data[key] = x.reshape(rows or self.rows, -1).copy()

    def tap(self, cell, key, router=False, global_rows=False):
        orig = cell.construct

        @functools.wraps(orig)
        def wrapped(*args, **kw):
            out = orig(*args, **kw)
            if router:
                self.save(key, out[1], integer=True)
                self.save(key.replace("ids_", "scores_"), out[0])
            else:
                self.save(key, out, self.rows * (TP if global_rows else 1))
            return out
        object.__setattr__(cell, "construct", wrapped)

    def install(self, net, layers):
        self.input_evidence(net)
        if net.pre_process:
            self.tap(net.embedding, "embed")
        if net.post_process:
            self.tap(net.decoder.final_layernorm, "norm")
            self.head_evidence(net)
        if net.mtp_process:
            self.mtp_evidence(net)
        for i, layer in layers.items():
            require(layer.mlp.router.layer_number == i and
                    bool(layer.mlp.router.is_hash_layer) == (i < 3), ("router identity", i))
            gamma = (net.config.cmhc_gamma if i <= net.config.cmhc_gamma_num_layers else 1.)
            for hc in (layer.attn_hc, layer.ffn_hc):
                require(hc.layer_number == i and hc._cmhc_gamma == gamma, ("CMHC layer", i))
            self.tap(layer.input_layernorm, f"attn_norm_{i}")
            self.tap(layer.self_attention, f"attn_{i}")
            self.tap(layer.attn_hc.output_cell, f"post_attn_{i}")
            self.tap(layer.pre_mlp_layernorm, f"ffn_norm_{i}")
            self.tap(layer.mlp.router, f"ids_{i}", router=True)
            self.tap(layer.mlp, f"ffn_{i}")
            self.tap(layer, f"layer_{i}")
            self.tap(layer.mlp.shared_experts, f"shared_{i}")
            if i == self.info["layers"][0]:
                for field, tag, global_rows in (
                        ("linear_qkv", "qkv", False), ("q_layernorm", "q_norm", False),
                        ("k_layernorm", "kv_norm", False), ("linear_qb", "q_up", True),
                        ("linear_kvb", "kv_up", True), ("core_attention", "context", True)):
                    self.tap(getattr(layer.self_attention, field), f"mla_{tag}_{i}",
                             global_rows=global_rows)

    def input_evidence(self, net):
        original = net._preprocess_input_labels_and_masks

        @functools.wraps(original)
        def observe(*args, **kw):
            result = original(*args, **kw)
            targets, mask, weights = result
            require("input_ids" not in self.data, "repeated input preprocessing")
            self.data["input_ids"] = args[0].asnumpy().reshape(-1).copy()
            self.data["target_ids"] = targets.asnumpy().reshape(-1).copy()
            weights_np = weights.asnumpy().reshape(-1).copy()
            require(np.all((weights_np == 0) | (weights_np == 1)), "nonbinary effective mask")
            self.data["loss_mask"] = weights_np.astype(np.uint8)
            require(tuple(mask.shape) == (2048, 2048) and mask.dtype == ms.uint8,
                    ("causal mask", mask.shape, mask.dtype))
            actual = mask.asnumpy()[:ENVELOPE, :ENVELOPE].copy()
            np.testing.assert_array_equal(actual, np.triu(np.ones_like(actual), k=1))
            self.data["causal_mask_effective"] = actual
            return result
        object.__setattr__(net, "_preprocess_input_labels_and_masks", observe)

    def head_evidence(self, net):
        original = net.output_layer.construct

        @functools.wraps(original)
        def observe(*args, **kw):
            out = original(*args, **kw)
            view = local(out)
            require(tuple(view.shape) in ((ENVELOPE, 1, V//TP), (ENVELOPE, V//TP)),
                    ("head shard", view.shape))
            self.heads.append(view.reshape(ENVELOPE, V//TP).astype(ms.float32).contiguous())
            return out
        object.__setattr__(net.output_layer, "construct", observe)
        original_loss = net.compute_language_model_loss

        @functools.wraps(original_loss)
        def loss(*args, **kw):
            result = original_loss(*args, **kw)
            labels = args[0] if args else kw["labels"]
            record = dict(labels=array_hash(labels.asnumpy().reshape(-1)), dtype=str(labels.dtype))
            scores = result if isinstance(result, (list, tuple)) else (result,)
            record["outputs"] = []
            for item in scores:
                value = local(item).astype(ms.float32).asnumpy()
                require(value.size > 0 and np.isfinite(value).all(), "invalid loss")
                record["outputs"].append(dict(shape=list(value.shape), sha256=array_hash(value),
                                              scalar=float(value.item()) if value.size == 1 else None))
            self.loss_calls.append(record)
            return result
        object.__setattr__(net, "compute_language_model_loss", loss)

    def mtp_evidence(self, net):
        draft = net.mtp.layers[0]
        for field in ("enorm", "hnorm", "eh_proj", "final_layernorm"):
            self.tap(getattr(draft, field), "mtp_" + field)
        self.tap(net.embedding, "mtp_embed")
        original = draft.construct

        @functools.wraps(original)
        def observe(*args, **kw):
            result = original(*args, **kw)
            self.data["mtp_shifted_ids"] = result[1].asnumpy().reshape(-1).copy()
            return result
        object.__setattr__(draft, "construct", observe)

    def validate(self, padded, target, mask):
        for tag, array in (("input_ids", padded), ("target_ids", target), ("loss_mask", mask)):
            require(self.data[tag].dtype == array.dtype and array_hash(self.data[tag]) == array_hash(array),
                    ("effective input", tag))
        indices = self.info["executed_layers"]
        require(set(self.comm) == set(indices) and all(rec["combined"] for rec in self.comm.values()),
                "incomplete dispatch or combine")
        expected_mc2 = {f"{i}.{name}" for i in indices
                        for name in ("linear_qb", "linear_kvb", "linear_proj")}
        require(len(self.calls) == len(expected_mc2) and
                {record["tag"] for record in self.calls} == expected_mc2, "missing MC2 calls")
        for i in indices:
            ids = self.data[f"ids_{i}"]
            require(ids.shape == (self.rows, K) and ids.min() >= 0 and ids.max() < E and
                    np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), ("route IDs", i))
            require(self.data[f"scores_{i}"].shape == ids.shape, ("route scores", i))
            detail = self.comm[i]
            require(detail["safe"] == (E if self.info["lane"] == 0 else 0)
                    and len(detail["blocks"]) == E//EP//6 and detail["ep_rank"] == self.info["lane"],
                    ("EP path", i))
            if self.info["lane"] == 0:
                ids = np.concatenate((np.arange(E*K).reshape(E, K) % E, ids))
            pos = np.arange(ids.size).reshape(ids.shape).T.reshape(-1)
            order = pos[np.argsort(ids.reshape(-1)[pos], kind="stable")]
            np.testing.assert_array_equal(order, self.data[f"order_{i}"])
            sends = np.bincount(ids.reshape(-1), minlength=E).reshape(EP, -1).sum(axis=1)
            require(detail["send"] == sends.tolist(), ("wrong destination", i))
        if self.info["mtp"]:
            np.testing.assert_array_equal(self.data["mtp_shifted_ids"], np.pad(padded[1:], (0, 1)))
            require(self.loss_calls and self.loss_calls[0]["labels"] ==
                    array_hash(np.pad(target[1:], (0, 1))), "MTP loss targets")

    def ep_class(self, native):
        cap = self

        class TraceEP(native):
            def _token_dispatch(self, device_mesh, cell, args):
                i = cell.probe_layer
                result = super()._token_dispatch(device_mesh, cell, args)
                require(i not in cap.comm, ("duplicate dispatch", i))
                _, (counts, _), _, send, recv, _, pads, _ = self.ctx
                if not self.use_safe_tokens or self.enable_async_d2h or self.moe_permute_fusion:
                    raise ValueError("unexpected dispatch semantics")
                ends = result[-1].asnumpy().reshape(-1).astype(np.int64)
                if len(ends) != E // cap.info["ep"] or int(ends[-1]) != sum(recv):
                    raise ValueError(("dispatch", i, ends.shape))
                info = dict(send=list(map(int, send)), recv=list(map(int, recv)),
                            safe=int(pads), ends=ends.tolist(), chunks=list(map(int, counts)),
                            group=str(self.ep_group), ep_rank=int(self.ep_rank),
                            payload_shape=list(result[0].shape), combined=False)
                inv = self.ctx[2].asnumpy().astype(np.int64).reshape(-1)
                if not np.array_equal(np.sort(inv), np.arange(len(inv))):
                    raise ValueError("invalid native source order")
                cap.data[f"order_{i}"] = np.argsort(inv).astype(np.int32)
                cap.comm[i] = info
                return result

            def _token_combine(self, device_mesh, cell, args, routed_output):
                out = super()._token_combine(device_mesh, cell, args, routed_output)
                i = cell.probe_layer
                cap.save(f"routed_{i}", out)
                cap.comm[i]["combined"] = True
                return out
        return TraceEP
