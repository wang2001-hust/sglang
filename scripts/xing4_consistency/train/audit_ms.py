"""Offline MindFormers validation, optionally followed by an exact same-side rerun check.

Never read another framework's outputs. A passing audit alone conveys no
agreement with SGLang, training update, throughput or production topology.
"""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from x4_layout import (
    TP, EP, V, H, E, K, MULT, ENVELOPE, REDUCED_CONFIG, REDUCED_MANIFEST, FULL_CONFIG,
    require, members, physical_groups, load_cases, labels, digest, array_hash, read, write,
)
from x4_weights import schema, owned_keys, SIZES

S = ENVELOPE // TP
LAYER_FIELDS = (
    "attn_hin", "attn_hres", "attn_hpost", "attn_norm", "attn", "post_attn",
    "ffn_hin", "ffn_hres", "ffn_hpost", "ffn_norm", "ids", "scores",
    "order", "gmm_in", "gmm_out", "routed", "shared", "ffn", "layer",
)


def sha(value):
    return bool(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))


def exact(a, b, tag):
    require(a.shape == b.shape and a.dtype == b.dtype and array_hash(a) == array_hash(b), tag)


def native_losses(rows, key, case, mtp, native_loss):
    """Verify the observations from GPTModel.compute_language_model_loss.

    With chunk_loss_num=1 the MTP call precedes the main head and returns
    per-token TP cross entropy. MindFormers applies its shifted mask *after*
    the observed call. The optional main call consumes the mask itself.
    Neither output is the independently gathered log_softmax used for scoring.
    """
    require(type(mtp) is bool and type(native_loss) is bool, "invalid loss switches")
    base = labels(case)
    n = len(base["tokens"])
    target = np.pad(base["labels"], (0, ENVELOPE-n+1), constant_values=-100)
    expected = []
    if mtp:
        require(n >= 3, ("no MTP labels", key))
        # MF roll_sequence(..., shifts=-1) appends zero, even for labels.
        expected.append(("mtp", np.pad(target[1:], (0, 1)), [ENVELOPE], n-2))
    if native_loss:
        expected.append(("primary", target, [1], n-1))
    require(len(rows) >= TP and len(rows) % TP == 0, ("loss rank count", key))
    observed, terminal, reference = 0, [], None
    for row in rows:
        r = row["rank"]
        tail = row["stage"] == row["pp"]-1
        require(row["post_process"] is tail and row["mtp"] is (mtp and tail)
                and row["native_loss"] is native_loss, ("loss stage", key, r))
        calls = row["cases"][key].get("loss_calls")
        require(isinstance(calls, list) and len(calls) == (len(expected) if tail else 0),
                ("native loss call count", key, r))
        observed += len(calls)
        if not tail:
            continue
        terminal.append(r)
        if mtp:
            require(row.get("mtp_loss_scaling_factor") == 0.1, ("MTP loss scale", key, r))
        local = []
        for call, (role, ids, shape, valid) in zip(calls, expected, strict=True):
            tag = (key, r, role)
            require(call["dtype"] == "Int32" and call["labels"] == array_hash(ids),
                    ("native loss labels or order", *tag))
            outputs = call["outputs"]
            require(isinstance(outputs, list) and len(outputs) == 1, ("native loss output count", *tag))
            out = outputs[0]
            require(out["shape"] == shape and type(out["shape"][0]) is int and sha(out["sha256"]),
                    ("native loss output geometry", *tag))
            scalar = out["scalar"]
            if role == "mtp":
                # The capture retains a digest only. It is not a reduced loss.
                require(scalar is None, ("unexpected MTP scalar", *tag))
            else:
                require(type(scalar) is float and np.isfinite(scalar) and
                        abs(scalar) <= float(np.finfo(np.float32).max) and float(np.float32(scalar)) == scalar and
                        array_hash(np.asarray([scalar], dtype="<f4")) == out["sha256"],
                        ("invalid primary loss scalar", *tag))
            local.append(dict(role=role, valid_labels=valid, labels_sha256=call["labels"],
                              shape=shape, sha256=out["sha256"], scalar=scalar,
                              reduction="unmasked_token_ce" if role == "mtp" else "masked_mean_ce"))
        if reference is None:
            reference = local
        require(local == reference, ("native loss TP disagreement", key, r))
    require(terminal == list(range(len(rows)-TP, len(rows))), ("terminal TP ranks", key))
    return dict(observed_calls=observed, terminal_ranks=terminal, calls_per_terminal_rank=len(reference),
                calls=reference,
                mtp_loss_scaling_factor=0.1 if mtp else None)


def topology(root):
    job_file = root / "ms_job.json"
    job, job_id = read(job_file), digest(job_file.read_bytes())
    require(job["side"] == "MS" and not job["mesh_only"] and job["envelope"] == ENVELOPE and
            (root/"status.txt").read_text().strip() == "complete", "unfinished MS run")
    require(job["input_sha256"] == digest((root/"trajectory.json").read_bytes()), "changed inputs")
    cases = load_cases(root/"trajectory.json")
    pp = len(job["partition"])
    n = sum(job["partition"])
    require(pp in (2, 4, 8) and n == (8 if job["reduced"] else 61), "stage count")
    require(sha(job["manifest"]) and ((job["manifest"] == REDUCED_MANIFEST) == job["reduced"]),
            "wrong manifest identity")
    spec = SimpleNamespace(keys=schema(n))
    files, _, _, _ = SIZES[n]
    rows, source_hashes, segments = [], {}, []
    require({d.name for d in root.glob("rank*") if d.is_dir()} == {f"rank{r}" for r in range(pp*TP)},
            "missing or extra rank")
    offset = 0
    while offset < pp:
        stamp = read(root / f"segment_{offset}.json")
        p = stamp["physical_pp"]
        require(stamp["complete"] and stamp["side"] == "MS" and not stamp["mesh_only"] and
                stamp["start"] == offset and stamp["stop"] == offset+p and
                0 < p <= pp-offset and len(stamp["ranks"]) == p * TP and stamp["logical_pp"] == pp,
                ("invalid segment", offset))
        hosts, pids = set(), set()
        segments.append(p)
        for local in range(p*TP):
            rank = offset*TP + local
            folder = root / f"rank{rank}"
            path = folder / "topology.json"
            require(stamp["ranks"][folder.name] == digest(path.read_bytes()), ("changed topology", rank))
            row = read(path)
            for key, value in members(local, p, offset, job["reduced"], pp).items():
                require(row[key] == value, ("topology", rank, key))
            for key, ranks in physical_groups(row).items():
                actual = row["groups"][key]
                require(actual["ranks"] == ranks and actual["local"] == ranks.index(local),
                        ("physical group", rank, key))
            traffic = row["traffic"]
            require(traffic["tp_reduce_scatter"] and traffic["ep_alltoall"] and
                    traffic["pp_dtype"] == "BF16" and traffic["state_shape"] == [S, 1, H*MULT],
                    ("preflight traffic", rank))
            if local >= TP:
                prev = rows[rank-TP]["traffic"]["send"]
                require(prev["sha256"] == traffic["receive"]["sha256"] and prev["dst"] == local
                        and traffic["receive"]["src"] == local-TP, ("preflight PP", rank))
            hosts.add((row["hostname"], row["device"]))
            pids.add((row["hostname"], row["pid"]))
            require(row["complete"] and row["side"] == "MS" and row["training"] and row["mc2"]
                    and row["slot_proof"] and row["tile_six"] and row["envelope"] == ENVELOPE
                    and row["job_sha256"] == job_id and row["input_sha256"] == job["input_sha256"]
                    and row["native_loss"] == job["native_loss"] == (not row["return_logits"])
                    and row["trainable_parameters"] > 0 and set(row["cases"]) == set(cases),
                    ("execution identity", rank))
            require(row["manifest"] == job["manifest"] and row["config"] ==
                    (REDUCED_CONFIG if job["reduced"] else FULL_CONFIG) and
                    row["metadata"]["tensors"] == len(spec.keys) and row["metadata"]["shards"] == files
                    and row["metadata"]["geometry_verified"], ("checkpoint", rank))
            mtp = job["requested_mtp"] and row["stage"] == pp-1
            executed = row["layers"] + ([n] if mtp else [])
            require(row["executed_layers"] == executed and row["mtp"] == mtp and
                    row["mtp_requested"] == job["requested_mtp"], ("MTP", rank))
            op = row["mhc"]
            require(op["mode"] == "vendor" and op["layers"] == executed and sha(op["vendor_sha256"])
                    and sha(op["proof_sha256"]) and op["pre"] == "aclnnMhcPreCmhc"
                    and op["post"] == "npu_mhc_post" and
                    set(op["parameters"]) == {f"{role}_{i}" for i in executed for role in ("attn", "ffn")},
                    ("CMHC", rank))
            samples = row["expert_samples"]
            for i in executed:
                for w in ("weight1", "weight2"):
                    group = samples[f"{i}.{w}"]
                    require(len(group) == E//EP and all(map(sha, group)), ("loaded experts", rank, i))
            data = (folder/"source_digests.json").read_bytes()
            require(digest(data) == row["source_table_sha256"], ("changed weight record", rank))
            keys = read(folder/"source_digests.json")
            require(set(keys) == owned_keys(spec, row, job["requested_mtp"]) and
                    len(keys) == row["num_tensors"], ("wrong source keys", rank))
            for key, value in keys.items():
                require(sha(value) and source_hashes.setdefault(key, value) == value,
                        ("conflicting source digest", rank, key))
            rows.append(row)
        require(len(hosts) == len(pids) == p*TP, ("device or worker collision", offset))
        offset += p
    require(set(source_hashes) == {k for k in spec.keys if job["requested_mtp"] or
                                   not k.startswith("mtp.")}, "incomplete global weight load")
    # These checks apply to all consumers of rank metadata, including the
    # cross-framework comparator. No additional model execution is required.
    losses = {k: native_losses(rows, k, case, job["requested_mtp"], job["native_loss"])
              for k, case in cases.items()}
    summary = dict(logical_pp=pp, physical_pp_waves=segments, tp=TP, ep=EP, cp=1, sp=True,
                   segmented=len(segments) > 1, layers=n, mtp=job["requested_mtp"],
                   reduced=job["reduced"], native_loss=job["native_loss"], manifest=job["manifest"],
                   loss_evidence=losses,
                   source_tensors=len(source_hashes), input_sha256=job["input_sha256"],
                   all_sources_sha256=digest(json.dumps(source_hashes, sort_keys=True).encode()),
                   software_hashes=job["script_hashes"], vendor_libraries=sorted(
                       {r["mhc"]["vendor_sha256"] for r in rows}))
    return cases, rows, summary


def array_record(value, name, rank):
    require(value.size > 0 and value.dtype.kind in "biuf" and np.isfinite(value).all(),
            ("empty, nonnumeric, or nonfinite", name, rank))
    return (value.shape, value.dtype.str, array_hash(value))


def check_residuals(meta, record, i, rank):
    """Both fused CMHC post calls emit [local sequence, batch, streams * H]."""
    for stem in ("post_attn", "layer"):
        key = f"{stem}_{i}"
        layout = meta["source_layout"][key]
        require(layout["shape"] == [S, 1, MULT*H] and layout["dtype"] == "BFloat16" and
                record[key][:2] == ((S, MULT*H), "<f4"), ("CMHC residual", rank, key, layout))


def live_rows(row, layer, n):
    """The last shifted input to NextN is padding. Its physical traffic remains audited."""
    draft = row["mtp"] and layer == row["executed_layers"][-1]
    require(not draft or layer == sum(row["partition"]), ("unexpected draft layer", layer))
    return n-int(draft)


def validate_dispatch(stage, layer, parts, real):
    """Independent per-expert all-to-all and safety-row accounting on this layer."""
    routes = np.stack([p["ids"] for p in parts])
    require(routes.shape == (TP, S, K) and routes.dtype == np.int32 and routes.min() >= 0
            and routes.max() < E and np.all(np.diff(np.sort(routes, axis=-1), axis=-1) > 0),
            ("routes", stage, layer))
    hist = np.stack([np.bincount(x.ravel(), minlength=E) for x in routes])
    hist[0] += K
    counts = hist.reshape(EP, EP, E//EP)
    matrix = counts.sum(axis=-1)
    for lane, part in enumerate(parts):
        row = part["comm"]
        expected = counts[:, lane].sum(axis=0).cumsum()
        require(row["combined"] and row["ep_rank"] == lane and row["safe"] == (E if lane == 0 else 0)
                and row["send"] == matrix[lane].tolist() and row["recv"] == matrix[:, lane].tolist()
                and row["ends"] == expected.tolist()
                and row["chunks"] == counts[:, lane].T.reshape(-1).tolist(), ("dispatch", layer, lane))
        first = lane * (E//EP)
        blocks, cursor = [], 0
        for j in range(0, E//EP, 6):
            stop = int(expected[j+5])
            blocks.append(dict(owner64=(first+j)//6, experts=[first+j, first+j+6],
                               first=cursor, end=stop, ends=(expected[j:j+6]-cursor).tolist()))
            cursor = stop
        require(row["blocks"] == blocks, ("GMM ownership", layer, lane))
        for field in ("in", "out"):
            key = f"gmm_{field}_{layer}"
            require(part[key] == ((cursor, 32), "|u1", row[key]), ("expert fingerprints", layer, lane))
    real_counts = np.bincount(routes.reshape(-1, K)[:real].ravel(), minlength=E)
    require(real_counts.sum() == real*K and matrix.sum() == (ENVELOPE+E)*K, ("lost rows", layer))
    return dict(real=real*K, sp_padding=(ENVELOPE-real)*K, safe=E*K,
                active=int(np.count_nonzero(real_counts)), empty=int((real_counts == 0).sum()),
                counts_sha256=array_hash(real_counts.astype("<i8")))


def head(root, key, base, records, rows, *, mtp=False):
    prefix, suffix = ("mtp_", ".mtp") if mtp else ("", "")
    n = len(base["tokens"]) - int(mtp)
    if mtp:
        base = dict(tokens=base["tokens"], shifted_tokens=base["tokens"][1:],
                    positions=base["positions"][:-1], labels=base["labels"][1:],
                    label_mask=base["label_mask"][1:], reply_mask=base["reply_mask"][1:],
                    causal_mask=base["causal_mask"][:-1, :-1])
    with np.load(root / f"{key}{suffix}.npz", allow_pickle=False) as data:
        for field, val in base.items():
            exact(data[field], val, ("head labels or mask", key, field))
        logits, lp = data["logits"], data["target_logprob"]
    require(logits.shape == (n, V) and logits.dtype == np.float32 and np.isfinite(logits).all()
            and lp.shape == (n-1,) and n > 1 and lp.dtype == np.float32 and np.isfinite(lp).all(),
            ("invalid vocabulary", key))
    lsha, psha = array_hash(logits), array_hash(lp)
    for lane, row in enumerate(rows[-TP:]):
        meta = row["cases"][key]
        if mtp:
            meta = meta["mtp_head"]
        rank = records[row["rank"]]
        shard = logits[:, lane*(V//TP):(lane+1)*(V//TP)]
        require(rank[prefix+"local_logits"] == array_record(shard, "shard", lane) and
                rank[prefix+"target_logprob"] == array_record(lp, "lp", lane)
                and rank[prefix+"greedy_logprob"][2] == meta["greedy_logprob"]
                and meta["logits"] == lsha and meta["logprob"] == psha and
                meta["local_logits"] == array_hash(shard) and meta["valid_labels"] == n-1 and
                meta["valid_replies"] == int(base["reply_mask"].sum()) and meta["raw_lm_head"],
                ("vocabulary reconstruction", key, lane))
    return dict(logits=lsha, logprob=psha, valid_labels=n-1, nonfinite=0,
                reply_labels=int(base["reply_mask"].sum()), rows=n, vocabulary=V)


def case_audit(root, key, case, rows):
    base = labels(case)
    n = len(base["tokens"])
    padded = np.pad(base["tokens"], (0, ENVELOPE-n))
    target = np.pad(base["labels"], (0, ENVELOPE-n+1), constant_values=-100)
    mask = np.pad(base["label_mask"], (0, ENVELOPE-n+1))
    triangular = np.triu(np.ones((ENVELOPE, ENVELOPE), np.uint8), k=1)
    records, layers = [], {}
    calls = live_hops = offline_hops = 0
    for start in range(0, len(rows), TP):
        layer_ids = rows[start]["executed_layers"]
        routed = {i: [] for i in layer_ids}
        for row in rows[start:start+TP]:
            r = row["rank"]
            meta = row["cases"][key]
            require(meta["independent"] and meta["count"] == n and meta["sp_rows"] == S and
                    meta["padded"] == ENVELOPE and row["executed_layers"] == layer_ids and
                    set(meta["comm"]) == set(map(str, layer_ids)), ("execution paths", key, r))
            mc2 = meta["mc2_calls"]
            require(len(mc2) == len(layer_ids)*3 and
                    {t["tag"] for t in mc2} == {f"{i}.{f}" for i in layer_ids
                                             for f in ("linear_qb", "linear_kvb", "linear_proj")} and
                    all(t["nonfinite"] == 0 for t in mc2), ("MC2", key, r))
            op = meta["mhc"]
            require(op["vendor_mapped"] and op["mode"] == "vendor" and
                    op["pre_calls"] == op["post_calls"] == 2*len(layer_ids), ("CMHC", key, r))
            calls += op["pre_calls"]
            with np.load(root/f"rank{r}"/f"{key}.npz", allow_pickle=False) as z:
                require(len(z.files) == len(set(z.files)), "duplicate NPZ field")
                for field, value in (("input_ids", padded), ("target_ids", target), ("loss_mask", mask),
                                     ("causal_mask_effective", triangular)):
                    exact(z[field], value, ("effective trajectory", key, field, r))
                record = {field: array_record(z[field], field, r) for field in z.files}
                records.append(record)
                for i in layer_ids:
                    require(all(f"{field}_{i}" in record for field in LAYER_FIELDS) and
                            record[f"scores_{i}"][0] == (S, K), ("missing layer evidence", i, r))
                    check_residuals(meta, record, i, r)
                    routed[i].append(dict(ids=z[f"ids_{i}"], comm=meta["comm"][str(i)],
                                          **{f"gmm_{f}_{i}": record[f"gmm_{f}_{i}"] for f in ("in", "out")}))
            if r >= TP:
                prev = rows[r-TP]["cases"][key]
                require(record["pp_in"] == records[r-TP]["pp_out"] and
                        record["pp_in"] == ((S, MULT*H), "<f4", meta["pp_in"]) and
                        prev["pp_out"] == meta["pp_in"] and prev["outgoing"] == meta["incoming"],
                        ("PP boundary", key, r))
                if meta["incoming"]["physical_pp_link"]:
                    live_hops += 1
                else:
                    offline_hops += 1
        for i in layer_ids:
            layers[i] = validate_dispatch(start//TP, i, routed[i], live_rows(rows[start], i, n))
    result = dict(pre_calls=calls, post_calls=calls, hccl_lanes=live_hops, offline_lanes=offline_hops,
                  primary=head(root, key, base, records, rows), routes=layers)
    if rows[-1]["mtp"]:
        result["mtp"] = head(root, key, base, records, rows, mtp=True)
    return result, records


def diff(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == np.float32 and a.size, "A/A shape")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "A/A nonfinite")
    neq = a.view("<u4") != b.view("<u4")
    where = np.unravel_index(int(neq.argmax()), a.shape) if neq.any() else None
    return dict(values=a.size, mismatched=int(neq.sum()), nonfinite=0,
                max_abs=float(np.max(np.abs(a-b))), first=list(map(int, where)) if where else None)


def repeat_check(root, repeated, key, left, right, rows):
    require(len(left) == len(right), "A/A rank count")
    changed = []
    for r, (a, b) in enumerate(zip(left, right)):
        require(a.keys() == b.keys(), ("A/A fields", key, r))
        for field in a:
            if a[field] != b[field]:
                changed.append(dict(rank=r, field=field, ref=a[field], repeat=b[field]))
    projections = {}
    for kind, suffix in (("primary", ""), ("mtp", ".mtp")):
        if kind == "mtp" and not rows[-1]["mtp"]:
            continue
        path = f"{key}{suffix}.npz"
        with np.load(root/path, allow_pickle=False) as a, np.load(repeated/path, allow_pickle=False) as b:
            projections[kind] = {field: diff(a[field], b[field]) for field in ("logits", "target_logprob")}
    return dict(changed_arrays=len(changed), examples=changed[:10], scores=projections,
                passed=not changed and not any(val["mismatched"] for scores in projections.values()
                                                for val in scores.values()))


def audit(root, repeated=None):
    cases, rows, summary = topology(root)
    loss_evidence = summary.pop("loss_evidence")
    summary.update(cases={}, production_accepted=False, cross_framework_verified=False,
                   same_side_repeat=repeated is not None, passed=True)
    if repeated is not None:
        require(root.resolve() != repeated.resolve(), "repeat requires separate runs")
        other_cases, others, details = topology(repeated)
        other_losses = details.pop("loss_evidence")
        require(cases == other_cases and all(summary[k] == v for k, v in details.items()), "A/A job mismatch")
        for a, b in zip(rows, others, strict=True):
            for k in ("code", "manifest", "expert_samples", "shapes", "mhc", "source_table_sha256"):
                require(a[k] == b[k], ("A/A implementation or weights", a["rank"], k))
        require(any(a["pid"] != b["pid"] or a["hostname"] != b["hostname"]
                    for a, b in zip(rows, others, strict=True)), "duplicate run evidence")
    for name, case in cases.items():
        result, record = case_audit(root, name, case, rows)
        result["loss_evidence"] = loss_evidence[name]
        if repeated is not None:
            _, repeat = case_audit(repeated, name, case, others)
            result["repeat"] = repeat_check(root, repeated, name, record, repeat, rows)
            changed = loss_evidence[name] != other_losses[name]
            result["repeat"]["native_loss_changed"] = changed
            if changed:
                result["repeat"]["loss_evidence"] = other_losses[name]
                result["repeat"]["passed"] = False
            summary["passed"] &= result["repeat"]["passed"]
        summary["cases"][name] = result
        print("MS_CASE", name, result["primary"], result.get("repeat", {}).get("passed"), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--repeat", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    require(not args.out.exists(), "new audit output required")
    report = audit(args.run, args.repeat)
    write(args.out, report)
    print("MS_AUDIT", report["passed"], report["physical_pp_waves"], report["source_tensors"])
    raise SystemExit(0 if report["passed"] else 1)
