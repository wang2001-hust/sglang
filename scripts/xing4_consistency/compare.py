"""Xing4 训练与推理逐位核对。只读取两份相互独立的运行记录。

    python -B compare.py MS_DIR SG_DIR --out NEW_REPORT_DIR

脚本需和 train、infer 同级。X4_REPO 指向已应用补丁的 SGLang 仓库。
先执行两侧的 topology 和 case_audit，再按实际 PP 段重建训练侧 SP、TP 和 EP。
对每条推理步骤按绝对位置拼接，用单侧审计给出的 canonical 摘要验证同一批数据。
只比较实际 token。GMM 以真实 token、TopK 槽和专家为坐标，去掉 safe 与补齐行。
负零有位差，非有限值、中途缺记录和无有效标签均不能通过。

summary.json 汇总主干与可选 MTP，cases/ 下保留逐 token 分数、边界和首个分叉。
主干预测 t+1，MTP 单独核对给定前缀下的 t+2。GMM 行摘要只计位差行数。
不同返回码中，0 表示所测跨侧记录一致，1 表示差异或证据无效。后者看 evidence_complete。
同侧复测与分块对照须另用各自的 audit_ms.py 和 audit_sg.py 运行。
本程序不执行前向，不会产生可用于后续模型输入的路由或隐藏状态。
"""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE/"train"), str(HERE/"infer")]
import audit_ms as ms
import audit_sg as sg
import x4_relay as relay
from x4_layout import (
    E, EP, ENVELOPE, F, H, K, MULT, TP, V, array_hash, digest,
    labels, read, require, write,
)
from slot_proof import reconstruct

SP = ENVELOPE // TP
LAYOUT_KEYS = (
    "logical_pp", "physical_pp_waves", "segmented", "tp", "ep", "cp", "sp", "layers",
    "mtp", "reduced", "manifest", "source_tensors", "input_sha256", "all_sources_sha256",
    "vendor_libraries",
)
RANK_KEYS = (
    "rank", "stage", "lane", "world", "pp", "tp", "ep", "cp", "dp", "sp", "etp", "efsdp",
    "experts", "layers", "partition", "dense", "sparse", "pipeline", "physical_world", "physical_pp",
    "physical_rank", "physical_stage", "stage_offset", "segmented", "mtp", "mtp_requested",
    "executed_layers", "mc2", "tile_six", "slot_proof", "envelope", "config", "manifest",
    "metadata", "num_tensors", "expert_samples",
)
HC_KEYS = ("mode", "handoff", "pre", "post", "vendor_sha256", "proof_sha256", "layers", "parameters")
MLA = ("mla_qkv", "mla_q_norm", "mla_kv_norm", "mla_q_up", "mla_kv_up", "mla_context")
COLUMN = set(MLA[-3:])
ATTN = ("attn_hin", "attn_hres", "attn_hpost", "attn_norm")
FFN = ("attn", "post_attn", "ffn_hin", "ffn_hres", "ffn_hpost", "ffn_norm",
       "ids", "scores", "gmm_in", "gmm_out", "routed", "shared", "ffn", "layer")
MTP_INPUTS = ("mtp_embed", "mtp_enorm", "mtp_hnorm", "mtp_eh_proj")
WIDTH = dict(
    embed=H, norm=H, pp_in=H*MULT, pp_out=H*MULT, attn_hin=H, attn_hres=MULT*MULT,
    attn_hpost=MULT, attn_norm=H, mla_qkv=2112, mla_q_norm=1536, mla_kv_norm=512,
    mla_q_up=6144, mla_kv_up=8192, mla_context=4096, attn=H, post_attn=H*MULT,
    ffn_hin=H, ffn_hres=MULT*MULT, ffn_hpost=MULT, ffn_norm=H, ids=K, scores=K,
    raw_scores=K, routed=H, shared=H, ffn=H, layer=H*MULT, mtp_final_layernorm=H,
    **{f: H for f in MTP_INPUTS},
)


def stable_hash(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def agree(a, b, keys, location):
    for k in keys:
        require(k in a and k in b and a[k] == b[k], ("identity mismatch", location, k))


def tensor_shape(row, name, shape, dtype, placement=None):
    record = row["shapes"].get(name)
    require(record is not None and record[0] == list(shape) and record[1] == dtype,
            ("parameter shape or dtype", row["rank"], name, record))
    if placement is not None:
        require(record[2] == placement, ("placement", row["rank"], name, record[2]))


def verify_shards(a, b, depth):
    """Check model-local parameter geometry, including transposed EP banks."""
    s0, s1, rep = "(Shard(dim=0),)", "(Shard(dim=1),)", "(Replicate(),)"
    if a["stage"] == 0 or a["mtp"]:
        key = "mtp.model.embed_tokens.weight" if a["mtp"] else "model.embed_tokens.weight"
        tensor_shape(a, "embedding.word_embeddings.weight", (V//TP, H), "BFloat16", s0)
        tensor_shape(b, key, (V//TP, H), "torch.bfloat16")
    if a["stage"] + 1 == a["pp"]:
        tensor_shape(a, "output_layer.weight", (V//TP, H), "BFloat16", s0)
        tensor_shape(b, "lm_head.weight", (V//TP, H), "torch.bfloat16")
    for i in a["executed_layers"]:
        x = f"decoder.layers.{i}." if i < depth else "mtp.layers.0.transformer_layer."
        y = f"model.layers.{i}." if i < depth else "mtp.model.decoder."
        for m, s, shape, place in (
            ("linear_qkv", "fused_qkv_a_proj_with_mqa", (2112, H), rep),
            ("linear_qb", "q_b_proj", (6144, 1536), s0),
            ("linear_kvb", "kv_b_proj", (8192, 512), s0),
            ("linear_proj", "o_proj", (H, 4096), s1),
        ):
            tensor_shape(a, x+f"self_attention.{m}.weight", shape, "BFloat16", place)
            tensor_shape(b, y+f"self_attn.{s}.weight", shape, "torch.bfloat16")
        tensor_shape(a, x+"mlp.router.weight", (E, H), "Float32", rep)
        tensor_shape(b, y+"mlp.gate.weight", (E, H), "torch.float32")
        if i < 3:
            tensor_shape(a, x+"mlp.router.tid2eid", (V, K), "Int32")
            tensor_shape(b, y+"mlp.topk.tid2eid", (V, K), "torch.int32")
        for m, s, shape in (("linear_fc1", "gate_up_proj", (2*F, H)), ("linear_fc2", "down_proj", (H, F))):
            tensor_shape(a, x+f"mlp.shared_experts.{m}.weight", shape, "BFloat16", rep)
            tensor_shape(b, y+f"mlp.shared_experts.{s}.weight", shape, "torch.bfloat16")
        for key, peer, d, f in (("weight1", "w13_weight", H, 2*F), ("weight2", "w2_weight", F, H)):
            tensor_shape(a, x+"mlp.experts."+key, (E//EP, d, f), "BFloat16", s0)
            tensor_shape(b, y+"mlp.experts."+peer, (E//EP, f, d), "torch.bfloat16")


def verify_op(a, b):
    agree(a, b, HC_KEYS, "CMHC")
    require(a["handoff"] == "bf16" and a["mode"] == "vendor" and
            all(ms.sha(a[k]) for k in ("proof_sha256", "vendor_sha256")), "unexpected CMHC handoff")
    require(a["layers"] and set(a["parameters"]) ==
            {f"{head}_{i}" for i in a["layers"] for head in ("attn", "ffn")}, "CMHC coverage")
    for key, params in a["parameters"].items():
        require(set(params) == {"phi", "alpha", "bias", "perm"}, ("CMHC fields", key))
        for field, shape in (("phi", [32, H*MULT]), ("alpha", [3]), ("bias", [32]), ("perm", [24, 4, 4])):
            require(params[field]["shape"] == shape and ms.sha(params[field]["sha256"]),
                    ("invalid CMHC parameters", key, field))


def verify_loading(left, right, a, b, source):
    rank = a["rank"]
    mapping = read(left/f"rank{rank}"/"dense_mapping.json")
    load = read(right/f"rank{rank}"/"load.json")
    mapped = {k for param in mapping.values() for k in param["sources"]}
    require(mapped == {k for k in source if ".ffn.experts." not in k}, ("dense mapping", rank))
    agree(load, b, ("rank", "layers", "experts", "metadata", "num_tensors", "nextn"), ("loader", rank))
    shadow = load["scheduler_only"]
    expected = set()
    if b["physical_stage"] == 0 and b["stage"]:
        expected.add("embed.weight")
    if b["physical_stage"]+1 == b["physical_pp"] and b["stage"]+1 < b["pp"]:
        expected.update(("head.weight", "norm.weight", "hc_head_scale", "hc_head_base", "hc_head_fn"))
    require(set(shadow) == expected and load["iterator"] == "FullBank" and
            load["consumed"] == len(source)+len(shadow) and load["source_sha256"] == b["source_table_sha256"],
            ("scheduler-only sources", rank))
    if b["mtp"]:
        draft = b["nextn"]
        require(draft["source"] == "live_sglang_target_norm" and draft["shared_head"] and
                draft["same_checkpoint_embedding"] and not draft["speculative"] and
                draft["mode"] == "teacher_forced_nextn_prefill" and draft["layer"] == sum(a["partition"]),
                ("wrong NextN source", rank))
    else:
        require(b["nextn"] is None, ("unexpected NextN", rank))
    return dict(dense_sources=len(mapped), mapping_sha256=stable_hash(mapping),
                loader_sha256=stable_hash(load), scheduler_only=shadow)


def cross_topology(left, right):
    cases, train, m = ms.topology(left)
    cases2, inference, s = sg.topology(right)
    require(cases == cases2 and cases and (left/"trajectory.json").read_bytes() ==
            (right/"trajectory.json").read_bytes(), "different frozen trajectories")
    agree(m, s, LAYOUT_KEYS, "model or grouping")
    require(len(train) == len(inference) == m["logical_pp"]*TP, "rank count")
    facts, hc, globals_ = [], {}, {}
    for r, (a, b) in enumerate(zip(train, inference, strict=True)):
        agree(a, b, RANK_KEYS, r)
        for axis in ("tp", "pp", "ep"):
            agree(a["groups"][axis], b["groups"][axis], ("ranks", "local"), (r, axis))
        require(a["training"] and not a["backward"] and not a["optimizer"] and b["loaded"],
                ("execution path", r))
        require(a["device"] == b["device"], ("device lane", r))
        # Hostnames may identify different containers. Preserve the physical
        # co-location relation inside each wave independently of their names.
        for previous in range(a["stage_offset"]*TP, r):
            require((a["hostname"] == train[previous]["hostname"]) ==
                    (b["hostname"] == inference[previous]["hostname"]), ("host mapping", previous, r))
        verify_shards(a, b, m["layers"])
        verify_op(a["mhc"], b["mhc"])
        for key, params in a["mhc"]["parameters"].items():
            require(hc.setdefault(key, params) == params, ("replicated CMHC weights", r, key))
        k = f"rank{r}/source_digests.json"
        src = read(left/k)
        require(src == read(right/k) and len(src) == a["num_tensors"], ("source ownership", r))
        globals_.update({k: v for k, v in src.items() if not k.startswith(("layers.", "mtp."))})
        loading = verify_loading(left, right, a, b, src)
        facts.append(dict(rank=r, physical_rank=a["physical_rank"], stage=a["stage"],
                          physical_stage=a["physical_stage"], lane=a["lane"], device=a["device"],
                          layers=a["executed_layers"], experts=a["experts"],
                          groups={axis: a["groups"][axis]["ranks"] for axis in ("tp", "ep", "pp")},
                          vendor=a["mhc"]["vendor_sha256"], certificate=a["mhc"]["proof_sha256"],
                          source_tensors=len(src), source_sha256=stable_hash(src),
                          samples_sha256=stable_hash(a["expert_samples"]), **loading))
    for record in facts:
        for k, v in record["scheduler_only"].items():
            require(v == globals_[k], ("scheduler uses a different checkpoint", record["rank"], k))
    require(len(hc) == 2*(m["layers"]+int(m["mtp"])), "CMHC coverage")
    summary = {key: m[key] for key in LAYOUT_KEYS}
    summary.update(partition=train[0]["partition"], config=train[0]["config"],
                   native_loss=m["native_loss"], rank_checks=facts, cmhc_parameters_sha256=stable_hash(hc),
                   sg_chunk=read(right/"run.json")["chunk"], production_accepted=False,
                   coverage="segmented_diagnostic" if m["segmented"] else "resident_forward",
                   same_side_retest_included=False, alternate_chunk_run_included=False,
                   mtp_scope="teacher_forced_nextn_prefill" if m["mtp"] else "not_executed")
    return cases, train, inference, summary


def point(a, b, where):
    left, right = a[where], b[where]
    result = dict(index=list(map(int, where)), ms=left.item(), sg=right.item())
    if a.dtype == np.float32:
        result.update(ms_bits=f"{left.view('<u4').item():08x}", sg_bits=f"{right.view('<u4').item():08x}")
    return result


def bit_diff(a, b):
    """Bitwise comparison; numerical magnitudes are secondary and computed in float64."""
    require(a.shape == b.shape and a.ndim >= 1 and a.size and
            a.dtype == b.dtype and a.dtype in (np.dtype("<f4"), np.dtype("<i4")), "array contract")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite boundary")
    neq = a.view("<u4") != b.view("<u4")
    total = int(neq.sum())
    result = dict(count=int(a.size), different=total, nonfinite=0, max_abs=0., first=None)
    if total:
        idx = np.unravel_index(int(neq.argmax()), a.shape)
        result["first"] = point(a, b, idx)
        gaps = np.abs(a[neq].astype(np.float64)-b[neq])
        largest = int(gaps.argmax())
        result["max_abs"] = float(gaps[largest])
        where = np.unravel_index(int(np.flatnonzero(neq)[largest]), a.shape)
        result["largest"] = point(a, b, where)
    return result


def slot_diff(a, b):
    """A differing digest denotes one differing expert row, never a numerical error bound."""
    require(a.shape == b.shape and a.dtype == b.dtype == np.uint8 and a.ndim == 3 and
            a.shape[1:] == (K, 32) and a.shape[0] > 0, "slot geometry")
    neq = (a != b).any(axis=-1)
    first = None
    if neq.any():
        idx = np.unravel_index(int(neq.argmax()), neq.shape)
        first = dict(index=list(map(int, idx)), ms=a[idx].tobytes().hex(), sg=b[idx].tobytes().hex())
    return dict(count=int(neq.size), different=int(neq.sum()), unit="expert_row_sha256",
                max_abs=None, nonfinite=0, first=first)


def assert_record(value, proof, key):
    require((value.shape, value.dtype.str, array_hash(value)) == proof, ("changed after audit", key))
    return value


def local_layout(field, local_rows):
    rows = local_rows * TP if field in COLUMN else local_rows
    return (rows, WIDTH[field]), "<i4" if field == "ids" else "<f4"


def merge(parts, field, count, local_rows):
    require(len(parts) == TP and 0 < count <= local_rows*TP, ("SP rows", field))
    shape, dtype = local_layout(field, local_rows)
    require(all(p.shape == shape and p.dtype.str == dtype and np.isfinite(p).all() for p in parts),
            ("bad local tensor", field, [p.shape for p in parts]))
    return np.ascontiguousarray(np.concatenate(parts, axis=int(field in COLUMN))[:count])


def layer_fields(first):
    return ATTN + (MLA if first else ()) + FFN


def step_paths(root, name, start, draft, rank):
    folder = root/f"rank{rank}"
    if draft:
        return folder/"mtp"/f"{name}.npz"
    return folder/f"{name}.{start:04d}.npz"


class SGReader:
    """Read only live PP data or a differing SG boundary after single-side canonicalization."""
    def __init__(self, root, name, proof, audit, n):
        self.root, self.name, self.proof, self.audit, self.n = root, name, proof, audit, n
        self.stack = self.files = None

    @contextmanager
    def stage(self):
        """Reuse NPZ central directories on mismatches. Never cache full rank tensors."""
        with ExitStack() as stack:
            self.stack, self.files = stack, {}
            try:
                yield
            finally:
                self.stack = self.files = None

    def schedule(self, draft):
        if draft:
            yield 0, self.n-1, SP
        else:
            for step in self.audit["steps"]:
                count = step["stop"] - step["start"]
                yield step["start"], count, (count+TP-1)//TP

    def raw_id(self, path, key):
        return path.relative_to(self.root).as_posix()+"/"+key

    def check_layout(self, first, key, field, draft):
        for start, _, size in self.schedule(draft):
            for r in range(first, first+TP):
                path = step_paths(self.root, self.name, start, draft, r)
                require(self.proof[self.raw_id(path, key)][:2] == local_layout(field, size),
                        ("SG tensor geometry", r, start, key))

    def read_group(self, first, start, draft, fields):
        group = []
        for r in range(first, first+TP):
            path = step_paths(self.root, self.name, start, draft, r)
            with ExitStack() as temporary:
                z = None if self.files is None else self.files.get(path)
                if z is None:
                    cache = self.files is not None and len(self.files) < 192
                    z = (self.stack if cache else temporary).enter_context(np.load(path, allow_pickle=False))
                    if cache:
                        self.files[path] = z
                group.append({key: assert_record(z[key], self.proof[self.raw_id(path, key)], key)
                              for key in fields})
        return group

    def read(self, first, key, field, draft=False):
        blocks = []
        for start, count, size in self.schedule(draft):
            group = self.read_group(first, start, draft, [key])
            blocks.append(merge([row[key] for row in group], field, count, size))
        return np.concatenate(blocks)

    def slots(self, first, i, draft):
        blocks = []
        for start, count, size in self.schedule(draft):
            group = self.read_group(first, start, draft, slot_keys(i))
            details = [read(step_paths(self.root, self.name, start, draft, r).with_suffix(".json"))
                       for r in range(first, first+TP)]
            _, hashes, pad = reconstruct(group, [m["comm"] for m in details], i, count)
            require(pad == (size*TP-count)*K, "SG slot count")
            blocks.append(hashes)
        return np.concatenate(blocks)


def slot_keys(i):
    return [f"{k}_{i}" for k in ("ids", "ffn_norm", "order", "gmm_in", "gmm_out")]


def sample_key(field, layer):
    return field if layer is None else f"{field}_{layer}"


class Pair:
    def __init__(self, reader):
        self.reader = reader
        self.canonical = reader.audit["canonical"]
        self.fields, self.auxiliary = {}, {}
        self.routing = {}
        self.seen = set()
        self.first_by_section = {"primary": None, "mtp": None}

    def put(self, key, stats, left, right, section, first_rank, layer=None):
        require(key not in self.fields, ("duplicate boundary", key))
        require((stats["different"] == 0) == (left == right), ("digest vs bit comparison", key))
        base = dict(section=section, layer=layer, stage=first_rank//TP)
        self.fields[key] = dict(**stats, ms_sha256=left, sg_sha256=right, **base)
        if stats["different"]:
            first = stats["first"]
            token = first["index"][0]
            history = self.case["tokens"] + self.case["decode"]
            event = dict(boundary=key, **base, **stats, position=token, input_token=history[token])
            target = token + (2 if section == "mtp" else 1)
            if target < len(history):
                event.update(target_position=target, label=history[target])
            if section == "mtp":
                event["phase"] = "teacher_forced_nextn_prefill"
                event["shifted_input"] = history[token+1]
                start, size = 0, SP
            else:
                step = next(x for x in self.reader.audit["steps"] if x["start"] <= token < x["stop"])
                event["phase"], start = step["mode"], step["start"]
                size = (step["stop"]-start+TP-1)//TP
            if "ms_expert" in first:
                lanes = (first["ms_expert"]//(E//EP), first["sg_expert"]//(E//EP))
            elif key in ("logits", "mtp_logits"):
                lanes = (first["index"][1]//(V//TP),)*2
            elif key.rsplit("_", 1)[0] in COLUMN:
                lanes = (first["index"][1]//WIDTH[key.rsplit("_", 1)[0]],)*2
            elif key.endswith("logprob"):
                lanes = None  # replicated across all TP lanes
            else:
                lanes = (token//SP, (token-start)//size)
            if lanes is not None:
                event.update(ms_rank=first_rank+lanes[0], sg_rank=first_rank+lanes[1])
            self.first_by_section[section] = self.first_by_section[section] or event

    def field(self, first, field, data, *, layer=None, draft=False, name=None):
        key = sample_key(field, layer)
        section = "mtp" if draft else "primary"
        self.reader.check_layout(first, key, field, draft)
        a = array_hash(data)
        if field in ("pp_out", "pp_in"):
            peer = self.reader.read(first, key, field)
            b = array_hash(peer)
        else:
            b = self.canonical[key]
            self.seen.add(key)
            peer = None if a == b else self.reader.read(first, key, field, draft)
        if peer is None:
            stats = dict(count=int(data.size), different=0, max_abs=0., first=None, nonfinite=0)
        else:
            require(array_hash(peer) == b, ("SG reassembly", key))
            stats = bit_diff(data, peer)
        self.put(name or key, stats, a, b, section, first, layer)
        return peer

    def expert(self, first, i, draft, group, meta, count):
        ids, slots, pad = reconstruct(group, [m["comm"] for m in meta], i, count)
        require(pad == (ENVELOPE-count)*K and ids.shape == (count, K), ("MS slots", i))
        id_key = f"ids_{i}"
        require(array_hash(ids) == self.fields[id_key]["ms_sha256"], ("routed IDs", i))
        peer_ids = ids
        if self.fields[id_key]["different"]:
            peer_ids = self.reader.read(first, id_key, "ids", draft)
        sg_calls = 1 if draft else len(self.reader.audit["steps"])
        sg_pad = sum((size*TP-n)*K for _, n, size in self.reader.schedule(draft))
        traffic = dict(real=count*K, safe_ms=E*K, safe_sg=E*K*sg_calls, padding_ms=pad, padding_sg=sg_pad)
        for side, route in (("ms", ids), ("sg", peer_ids)):
            counts = np.bincount(route.ravel(), minlength=E)
            require(len(counts) == E and counts.sum() == count*K, ("route inventory", i))
            senders = (np.arange(count)//SP if side == "ms" else
                       np.concatenate([np.arange(n)//size for _, n, size in self.reader.schedule(draft)]))
            destinations = route // (E//EP)
            matrix = np.bincount((senders[:, None]*EP+destinations).ravel(),
                                 minlength=EP*EP).reshape(EP, EP)
            require(int(matrix.sum()) == count*K, ("effective all-to-all", i, side))
            traffic[side] = dict(active=int((counts > 0).sum()), empty=int((counts == 0).sum()),
                                 per_expert=counts.tolist(), owner_totals=counts.reshape(EP, -1).sum(1).tolist(),
                                 sender_to_owner=matrix.tolist(), remote=int(matrix.sum()-np.trace(matrix)))
        self.routing[i] = traffic
        if not draft:
            for step in self.reader.audit["steps"]:
                n = step["stop"]-step["start"]
                size = (n+TP-1)//TP
                owners = peer_ids[step["start"]:step["stop"]]//(E//EP)
                remote = int((owners != (np.arange(n)//size)[:, None]).sum())
                require(step["experts"][i]["remote"] == remote and step["experts"][i]["real"] == n*K,
                        ("SG live traffic", step["start"], i))
        other = None
        for index, stem in enumerate(("gmm_in", "gmm_out")):
            key = f"{stem}_{i}"
            left = slots[:, :, index, :]
            a, b = array_hash(left), self.canonical[key]
            self.seen.add(key)
            if a != b:
                if other is None:
                    other = self.reader.slots(first, i, draft)
                right = other[:, :, index, :]
                require(array_hash(right) == b, ("SG slot digest", i, stem))
                stats = slot_diff(left, right)
                row, slot = stats["first"]["index"]
                stats["first"].update(ms_expert=int(ids[row, slot]), sg_expert=int(peer_ids[row, slot]))
            else:
                stats = dict(count=count*K, different=0, unit="expert_row_sha256", max_abs=None,
                             nonfinite=0, first=None)
            self.put(key, stats, a, b, "mtp" if draft else "primary", first, i)
        # The inference side also observes the original TopK weights before
        # converting them to the coefficients actually consumed by combine.
        raw = f"raw_scores_{i}"
        self.reader.check_layout(first, raw, "raw_scores", draft)
        self.auxiliary[raw] = self.canonical[raw]
        self.seen.add(raw)

    def stage(self, root, rows, proofs):
        first = rows[0]["rank"]
        name, n = self.reader.name, self.reader.n
        stage = rows[0]["stage"]
        meta = [r["cases"][name] for r in rows]
        with self.reader.stage(), ExitStack() as stack:
            group = [stack.enter_context(np.load(root/f"rank{r['rank']}"/f"{name}.npz",
                                                  allow_pickle=False)) for r in rows]

            def read_ms(lane, key):
                return assert_record(group[lane][key], proofs[first+lane][key], key)

            def compare(field, layer=None, draft=False, label=None):
                key = sample_key(field, layer)
                value = merge([read_ms(lane, key) for lane in range(TP)], field, n-int(draft), SP)
                self.field(first, field, value, layer=layer, draft=draft, name=label)

            def block(i, draft=False):
                for field in layer_fields(not draft and i == rows[0]["layers"][0]):
                    if field == "gmm_in":
                        slot_group = [{k: read_ms(lane, k) for k in slot_keys(i)} for lane in range(TP)]
                        self.expert(first, i, draft, slot_group, meta, n-int(draft))
                    elif field != "gmm_out":
                        compare(field, i, draft)

            if stage:
                compare("pp_in", label=f"pp_in_stage_{stage}")
            else:
                compare("embed")
            for i in rows[0]["layers"]:
                block(i)
            if stage+1 < rows[0]["pp"]:
                producer = f"layer_{rows[0]['layers'][-1]}"
                for lane in range(TP):
                    record = proofs[first+lane]
                    require(record["pp_out"] == record[producer], ("MS PP producer", name, first+lane))
                compare("pp_out", label=f"pp_out_stage_{stage}")
            else:
                compare("norm")
                if rows[0]["mtp"]:
                    expected = np.pad(labels(self.case)["tokens"][1:], (0, ENVELOPE-n+1))
                    for lane in range(TP):
                        ms.exact(read_ms(lane, "mtp_shifted_ids"), expected, "MS MTP token shift")
                    for field in MTP_INPUTS:
                        compare(field, draft=True)
                    block(rows[0]["executed_layers"][-1], draft=True)
                    compare("mtp_final_layernorm", draft=True)

    def scores(self, left, right, train, proofs, values, draft=False):
        name, n = self.reader.name, self.reader.n
        offset = 2 if draft else 1
        prefix = "mtp_" if draft else ""
        section = "mtp" if draft else "primary"
        tail = len(train)-TP
        with np.load(left/f"{name}{'.mtp' if draft else ''}.npz", allow_pickle=False) as z:
            logits, target = z["logits"], z["target_logprob"]
        with np.load(left/f"rank{tail}"/f"{name}.npz", allow_pickle=False) as z:
            greedy = z[prefix+"greedy_logprob"]
        logits_s, target_s, greedy_s = (values[prefix+field] for field in
                                        ("logits", "target_logprob", "greedy_logprob"))
        base = labels(self.case)
        count = n-int(draft)
        require(count > 1 and logits.shape == logits_s.shape == (count, V) and
                target.shape == target_s.shape == (count-1,) and greedy.shape == greedy_s.shape == (count,),
                ("head geometry", name, section))
        for lane in range(TP):
            record = proofs[tail+lane]
            piece = logits[:, lane*(V//TP):(lane+1)*(V//TP)]
            for field, array in (("local_logits", piece), ("greedy_logprob", greedy), ("target_logprob", target)):
                assert_record(array, record[prefix+field], prefix+field)
        for field, a, b in (("logits", logits, logits_s), ("target_logprob", target, target_s),
                            ("greedy_logprob", greedy, greedy_s)):
            key = prefix + field
            require(a.dtype == b.dtype == np.float32 and np.isfinite(a).all() and np.isfinite(b).all(),
                    ("invalid scores", key))
            bsha = array_hash(b)
            require(self.canonical[key] == bsha, ("SG score digest", key))
            self.seen.add(key)
            if field == "logits":
                stats, logit_rows = vocabulary_diff(a, b)
            else:
                stats = bit_diff(a, b)
            self.put(key, stats, array_hash(a), bsha, section, tail)
        reply = base["reply_mask"][int(draft):].astype(bool)
        response = None if draft else read(right/f"{name}.response.json")
        api = None if draft else api_scores(response, base, self.case, logits, greedy, target)
        entries = []
        for i in range(count):
            item = dict(row=i, position=i, input_token=int(base["tokens"][i]),
                        logits=logit_rows[i], greedy_id_ms=int(logits[i].argmax()),
                        greedy_id_sg=int(logits_s[i].argmax()),
                        greedy_logprob=scalar_pair(greedy[i], greedy_s[i]))
            if draft:
                item["shifted_input"] = int(base["tokens"][i+1])
                item["phase"] = "teacher_forced_nextn_prefill"
            else:
                item["phase"] = next(step["mode"] for step in self.reader.audit["steps"]
                                     if step["start"] <= i < step["stop"])
            if i < count-1:
                item.update(target_position=i+offset, label=int(base["tokens"][i+offset]),
                            reply=bool(reply[i]), target_logprob=scalar_pair(target[i], target_s[i]))
            entries.append(item)
        return dict(target_offset=offset, rows=count, valid_labels=count-1, valid_replies=int(reply.sum()),
                    logits=self.fields[prefix+"logits"], target_logprob=self.fields[prefix+"target_logprob"],
                    greedy_logprob=self.fields[prefix+"greedy_logprob"],
                    reply_logprob=masked_diff(target, target_s, reply),
                    prompt_logprob=masked_diff(target, target_s, ~reply),
                    per_token=entries, api=api)


def scalar_pair(a, b):
    require(np.isfinite(a) and np.isfinite(b), "nonfinite score")
    return dict(ms=float(a), sg=float(b), equal_bits=bool(a.view("<u4") == b.view("<u4")),
                abs_diff=abs(float(a)-float(b)))


def masked_diff(a, b, mask):
    require(mask.shape == a.shape == b.shape and mask.dtype == np.bool_, "score mask")
    if not mask.any():
        return None
    positions = np.flatnonzero(mask)
    result = bit_diff(a[mask], b[mask])
    if result["first"]:
        for key in ("first", "largest"):
            result[key]["index"][0] = int(positions[result[key]["index"][0]])
    return result


def vocabulary_diff(a, b):
    """Stream row-wise so a disagreement never creates an extra full float64 vocabulary."""
    require(a.ndim == 2 and a.shape == b.shape and a.shape[1] == V and len(a) and
            a.dtype == b.dtype == np.float32, "vocabulary shape or dtype")
    detail = []
    summary = dict(count=int(a.size), different=0, nonfinite=0, max_abs=0., first=None)
    for row, (left, right) in enumerate(zip(a, b, strict=True)):
        stats = bit_diff(left, right)
        stats.update(ms_sha256=array_hash(left), sg_sha256=array_hash(right))
        if stats["first"]:
            stats["first"]["index"].insert(0, row)
            summary["first"] = summary["first"] or stats["first"]
            stats["largest"]["index"].insert(0, row)
            if "largest" not in summary or stats["max_abs"] > summary["max_abs"]:
                summary["largest"] = stats["largest"]
        summary["different"] += stats["different"]
        summary["max_abs"] = max(stats["max_abs"], summary["max_abs"])
        detail.append(stats)
    return summary, detail


def api_scores(response, base, case, logits, greedy, targets):
    """Compare reported SGLang scores only at their actual token IDs."""
    prompt = len(case["tokens"])
    meta = response["meta_info"]
    inputs, outputs = meta["input_token_logprobs"], meta["output_token_logprobs"]
    require(len(inputs) == prompt and list(inputs[0][:2]) == [None, case["tokens"][0]] and
            len(outputs) == len(case["decode"])+1 and
            [r[1] for r in inputs] == case["tokens"] and [r[1] for r in outputs] == response["output_ids"],
            "API token identity")
    require(all(type(r[1]) is int and 0 <= r[1] < V and type(r[0]) in (float, int) and
                np.isfinite(r[0]) for r in inputs[1:]+outputs), "API invalid values")
    comparable, forced = [], []
    for i, record in enumerate(inputs[1:] + outputs[:-1]):
        if record[1] == int(base["labels"][i]):
            comparable.append((i, record[0]))
        else:
            require(i+1 >= prompt, "API prompt changed")
            forced.append(dict(position=i+1, forced=int(base["labels"][i]), sampled=record[1]))
    idx, vals = zip(*comparable, strict=True)
    ids = np.asarray(response["output_ids"], np.int32)
    suffix = logits[prompt-1:]
    chosen = suffix[np.arange(len(ids)), ids]
    expected = np.array([r[0] for r in outputs], np.float32)
    checks = dict(same_token=bit_diff(targets[list(idx)], np.asarray(vals, np.float32)),
                  greedy_id=bit_diff(suffix.argmax(axis=1).astype(np.int32), ids),
                  greedy_value=bit_diff(suffix.max(axis=1), chosen),
                  greedy_logprob=bit_diff(greedy[prompt-1:], expected))
    for field, result in checks.items():
        if result["first"]:
            for key in ("first", "largest"):
                i = result[key]["index"][0]
                result[key]["index"][0] = idx[i] if field == "same_token" else prompt-1+i
    changed = [(k, d) for k, d in checks.items() if d["different"]]
    first = None
    if changed:
        k, diff = min(changed, key=lambda kv: kv[1]["first"]["index"][0])
        first = dict(boundary="api."+k, section="primary", position=diff["first"]["index"][0], **diff)
    return dict(**checks, compared_positions=[i+1 for i in idx], forced_other=forced,
                first=first, passed=not changed)


def section_summary(pair, scores, name):
    fields = {k: v for k, v in pair.fields.items() if v["section"] == name}
    count = len(fields)
    changed = [k for k, v in fields.items() if v["different"]]
    result = {key: val for key, val in scores.items() if key not in ("per_token", "api")}
    first = pair.first_by_section[name] or (scores["api"] and scores["api"]["first"])
    numeric = [(k, d) for k, d in fields.items() if d["max_abs"] is not None and not k.startswith("ids_")]
    largest_name, largest = max(numeric, key=lambda kv: (kv[1]["max_abs"], kv[1]["different"]))
    result.update(boundaries=count, changed_boundaries=len(changed), first=first,
                  different_expert_rows=sum(v["different"] for v in fields.values() if "unit" in v),
                  different_route_ids=sum(v["different"] for k, v in fields.items() if k.startswith("ids_")),
                  max_abs=largest["max_abs"],
                  largest=(dict(boundary=largest_name, **largest["largest"]) if largest["different"] else None),
                  passed=not changed and (scores["api"] is None or scores["api"]["passed"]))
    return result


def check_links(left, name, train, train_audit):
    """Validate actual live endpoints and re-open only MS's own inter-wave exports."""
    live = offline = 0
    for row in train:
        if not row["stage"]:
            continue
        dst = row["physical_rank"]
        meta = row["cases"][name]
        link = meta["incoming"]
        if row["physical_stage"]:
            require(link == dict(physical_pp_link=True, src=dst-TP, dst=dst, dtype="BF16"),
                    ("bad physical MS PP", row["rank"], name))
            live += 1
        else:
            state, receipt = relay.load(left, row, name)
            require(receipt == link and array_hash(state) == meta["pp_in"],
                    ("bad MS residual export", row["rank"], name))
            offline += 1
    require(live == train_audit["hccl_lanes"] and offline == train_audit["offline_lanes"] and
            live+offline == len(train)-TP, ("PP evidence count", name))


def compare_case(left, right, name, case, train, engine):
    train_audit, train_raw = ms.case_audit(left, name, case, train)
    check_links(left, name, train, train_audit)
    sg_audit, sg_raw, sg_values = sg.case_audit(right, name, case, engine)
    base = labels(case)
    n = len(base["tokens"])
    require(sg_audit["tokens"] == n and train_audit["primary"]["valid_labels"] ==
            sg_audit["valid_labels"] == n-1 > 0, ("token coverage", name))
    reader = SGReader(right, name, sg_raw, sg_audit, n)
    pair = Pair(reader)
    pair.case = case
    for begin in range(0, len(train), TP):
        pair.stage(left, train[begin:begin+TP], train_raw)
    require(pair.routing.keys() == train_audit["routes"].keys(), ("layer coverage", name))
    for i, traffic in pair.routing.items():
        routes = train_audit["routes"][i]
        require((traffic["real"], traffic["safe_ms"], traffic["padding_ms"]) ==
                (routes["real"], routes["safe"], routes["sp_padding"]) and
                routes["counts_sha256"] == array_hash(np.asarray(traffic["ms"]["per_expert"], dtype="<i8")),
                ("MS live traffic", name, i))
    heads = {"primary": pair.scores(left, right, train, train_raw, sg_values)}
    if train[-1]["mtp"]:
        heads["mtp"] = pair.scores(left, right, train, train_raw, sg_values, draft=True)
    require(set(pair.canonical) == pair.seen, ("partial canonical coverage", name,
                                              sorted(set(pair.canonical)-pair.seen)[:8]))
    # Report in dependency order. The target head and NextN operate on the
    # same target norm, so a primary disagreement precedes draft diagnostics.
    main = section_summary(pair, heads["primary"], "primary")
    main["passed"] &= sg_audit["passed"]
    if not sg_audit["passed"] and main["first"] is None:
        main["first"] = dict(boundary="sg_api", section="primary", details=sg_audit["api"])
    draft = section_summary(pair, heads["mtp"], "mtp") if "mtp" in heads else None
    steps = [{k: v for k, v in step.items() if k in ("start", "stop", "mode")} for step in sg_audit["steps"]]
    summary = dict(primary=main, mtp=draft, first=main["first"] or (draft and draft["first"]),
                   causal_inputs_sha256={k: array_hash(v) for k, v in base.items()},
                   prompt_tokens=len(case["tokens"]), decode_tokens=len(case["decode"]),
                   steps=steps, api_ms=heads["primary"]["api"]["passed"], api_sg=sg_audit["passed"],
                   effective_tokens=n, nonfinite=0, pp_hccl_lanes=train_audit["hccl_lanes"],
                   pp_offline_lanes=train_audit["offline_lanes"], ms_pre_calls=train_audit["pre_calls"],
                   ms_post_calls=train_audit["post_calls"],
                   passed=main["passed"] and (draft is None or draft["passed"]))
    summary["sg_pre_calls"] = summary["sg_post_calls"] = 2*TP*(
        len(steps)*sum(train[0]["partition"]) + int(draft is not None))
    summary["sg_pp_hccl_lanes"] = len(steps)*train_audit["hccl_lanes"]
    summary["sg_pp_offline_lanes"] = len(steps)*train_audit["offline_lanes"]
    require(summary["ms_pre_calls"] == summary["ms_post_calls"] ==
            2*TP*(sum(train[0]["partition"])+int(draft is not None)), "MS CMHC calls")
    detail = dict(summary=summary, scores=heads, boundaries=pair.fields, experts=pair.routing,
                  api_sg=sg_audit["api"], sg_observed_before_reweighting=pair.auxiliary)
    canonical = {k: (v["ms_sha256"], v["sg_sha256"]) for k, v in pair.fields.items()}
    return summary, detail, canonical


def totals(cases, section):
    values = [row[section] for row in cases.values() if row[section] is not None]
    if not values:
        return None
    require(len(values) == len(cases), "partial head coverage")
    result = dict(valid_labels=sum(v["valid_labels"] for v in values),
                  valid_replies=sum(v["valid_replies"] for v in values),
                  max_abs=max(v["max_abs"] for v in values),
                  different_route_ids=sum(v["different_route_ids"] for v in values),
                  different_expert_rows=sum(v["different_expert_rows"] for v in values),
                  changed_boundaries=sum(v["changed_boundaries"] for v in values),
                  nonfinite=0, passed=all(v["passed"] for v in values))
    for field in ("logits", "target_logprob", "greedy_logprob", "reply_logprob", "prompt_logprob"):
        scores = [row[field] for row in values if row[field] is not None]
        result[field] = None if not scores else dict(
            count=sum(v["count"] for v in scores), different=sum(v["different"] for v in scores),
            max_abs=max(v["max_abs"] for v in scores))
    return result


def compare(left, right, out):
    cases, train, engine, summary = cross_topology(left, right)
    summary.update(ms=str(left), sg=str(right), cases={}, first=None, passed=True)
    seen = {}
    for name, case in cases.items():
        result, detail, canonical = compare_case(left, right, name, case, train, engine)
        history = tuple(case["tokens"] + case["decode"])
        if history in seen:
            prev, fields = seen[history]
            require(canonical.keys() == fields.keys(), "inconsistent history coverage")
            changed = [k for k in canonical if canonical[k] != fields[k]]
            result["same_history"] = dict(reference=prev, changed=sorted(changed), passed=not changed)
            result["passed"] &= not changed
            for k in changed:
                section = detail["boundaries"][k]["section"]
                event = dict(boundary=k, section=section, kind="same_history", reference=prev)
                result[section]["passed"] = False
                result[section]["first"] = result[section]["first"] or event
                result["first"] = result["first"] or event
        else:
            seen[history] = (name, canonical)
        if result["first"] is not None and summary["first"] is None:
            summary["first"] = dict(case=name, **result["first"])
        summary["cases"][name] = result
        summary["passed"] &= result["passed"]
        write(out/"cases"/f"{name}.json", detail)
        print("CROSS_CASE", name, result["passed"], result["first"], flush=True)
    summary.update(primary=totals(summary["cases"], "primary"), nextn=totals(summary["cases"], "mtp"),
                   nonfinite=0, evidence_complete=True)
    for field in ("effective_tokens", "ms_pre_calls", "ms_post_calls", "sg_pre_calls", "sg_post_calls",
                  "pp_hccl_lanes", "pp_offline_lanes", "sg_pp_hccl_lanes", "sg_pp_offline_lanes"):
        summary[field] = sum(r[field] for r in summary["cases"].values())
    summary["decode_steps"] = sum(step["mode"] == "decode" for r in summary["cases"].values()
                                  for step in r["steps"])
    summary["chunk_split_observed"] = any(sum(s["mode"] == "prefill" for s in r["steps"]) > 1
                                           for r in summary["cases"].values())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ms_dir", type=Path)
    p.add_argument("sg_dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    left, right, out = (s.resolve() for s in (args.ms_dir, args.sg_dir, args.out))
    require(left != right and not any(out.is_relative_to(d) for d in (left, right)),
            "separate MS, SG and report directories required")
    out.mkdir(exist_ok=False, parents=True, mode=0o700)
    (out/"cases").mkdir(mode=0o700)
    try:
        report = compare(left, right, out)
    except Exception as exc:
        write(out/"summary.json", dict(passed=False, production_accepted=False, evidence_complete=False,
                                       error=type(exc).__name__, reason=str(exc)[:1600]))
        raise
    write(out/"summary.json", report)
    print("CROSS", report["passed"], report["primary"], report["nextn"], flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
