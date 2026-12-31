"""Offline SGLang evidence check. Optional same-side A/A and chunk/full checks."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
for path in (HERE.parent/"train", Path(os.environ.get("X4_REPO", "/workspace/sglang"))/"scripts/xing4_single",
             HERE.parents[1]/"Xing4-skill-single/scripts/xing4_single"):
    if path.is_dir():
        sys.path.insert(0, str(path))

from x4_layout import (
    H, V, EP, E, K, ENVELOPE, TP, REDUCED_CONFIG, FULL_CONFIG, REDUCED_MANIFEST,
    array_hash, digest, labels, load_cases, members, physical_groups, read, require, write,
)
from x4_weights import schema, owned_keys, SIZES
from x4_sg_contract import (
    BASE, boundary_claim, check_sampled_inputs, check_steps, resume, same_sample_suffix,
)
from audit_ms import exact, sha
# These two v36 helpers operate on a single four-rank EP group only. Do not
# use the old single-node world, layer count, manifest, or top-level checks.
from analyze import routing, diff
from slot_proof import reconstruct


def topology(root):
    run = read(root/"run.json")
    cases = load_cases(root/"trajectory.json")
    pp, physical = run["logical_pp"], run["physical_pp"]
    depth = sum(run["partition"])
    require(run["side"] == "SG" and not run["pilot"] and not list(root.glob("failure_*.json"))
            and (root/"status.txt").read_text().strip() == "complete"
            and (root/"head.txt").read_text().strip() == BASE, "unfinished or unrelated run")
    require(run["input_sha256"] == digest((root/"trajectory.json").read_bytes()) and run["cases"] == cases,
            "wrong frozen trajectory")
    require(run["envelope"] == ENVELOPE and all(run[k] for k in
            ("mc2", "reserve", "shared_shape", "gate_shape", "tile_six", "slot_proof", "k_major")),
            "wrong scoring switches")
    require(sha(run["manifest"]) and (run["manifest"] == REDUCED_MANIFEST) == run["reduced"]
            and depth == (8 if run["reduced"] else 61) and run["config"] ==
            (REDUCED_CONFIG if run["reduced"] else FULL_CONFIG), "checkpoint scope")
    spec = SimpleNamespace(keys=schema(depth))
    files, tensors, size, disk = SIZES[depth]
    meta = run["metadata"]
    require((meta["shards"], meta["tensors"], meta["payload_bytes"], meta["shard_bytes"])
            == (files, tensors, size, disk) and meta["geometry_verified"]
            and meta["manifest"] == run["manifest"] and meta["config"] == run["config"],
            "checkpoint metadata")
    require({d.name for d in root.glob("rank*") if d.is_dir()} == {f"rank{r}" for r in range(pp*TP)},
            "missing or extra ranks")
    rows, source_hashes, segments = [], {}, []
    for offset in range(0, pp, physical):
        stamp = read(root/f"segment_{offset}.json")
        require(stamp["job"] == run["job"] and stamp["side"] == "SG" and stamp["complete"]
                and stamp["start"] == offset and stamp["stop"] == offset+physical
                and stamp["physical_pp"] == physical and stamp["logical_pp"] == pp, "wrong SG wave")
        segments.append(physical)
        hosts, pids = set(), set()
        for local in range(physical*TP):
            rank = offset*TP+local
            folder = root/f"rank{rank}"
            row = read(folder/"topology.json")
            expected = members(local, physical, offset, run["reduced"], pp)
            require(all(row[name] == val for name, val in expected.items()), ("topology", rank))
            require(stamp["ranks"][folder.name] == digest((folder/"topology.json").read_bytes())
                    and row["loaded"] and row["side"] == "SG" and row["job"] == run["job"]
                    and row["metadata"] == meta and row["input_sha256"] == run["input_sha256"]
                    and row["mc2"] and row["slot_proof"] and row["tile_six"] and row["k_major"]
                    and row["envelope"] == ENVELOPE and not row["fast_input_logprobs"], ("identity", rank))
            for axis, group in physical_groups(row).items():
                actual = row["groups"][axis]
                require(actual["ranks"] == group and actual["local"] == group.index(local),
                        ("physical group", rank, axis))
            hosts.add((row["hostname"], row["device"]))
            pids.add((row["hostname"], row["pid"]))
            mtp = run["mtp"] and row["stage"] == pp-1
            executed = row["layers"] + ([depth] if mtp else [])
            require(row["executed_layers"] == executed and row["mtp"] == mtp
                    and row["mtp_requested"] == run["mtp"], ("NextN coverage", rank))
            op = row["mhc"]
            require(op["layers"] == executed and op["mode"] == "vendor" and sha(op["vendor_sha256"])
                    and sha(op["proof_sha256"]) and op["pre"] == "aclnnMhcPreCmhc"
                    and op["post"] == "npu_mhc_post"
                    and set(op["parameters"]) == {f"{role}_{i}" for i in executed for role in ("attn","ffn")},
                    ("operator identity", rank))
            for i in executed:
                for key in ("weight1", "weight2"):
                    samples = row["expert_samples"][f"{i}.{key}"]
                    require(len(samples) == E//EP and all(map(sha, samples)), ("expert samples", rank, i))
                prefix = f"model.layers.{i}." if i != depth else "mtp.model.decoder."
                for attr, shape in (("w13_weight", [96, 4096, H]), ("w2_weight", [96, H, 2048])):
                    require(row["shapes"][prefix+"mlp.experts."+attr] == [shape, "torch.bfloat16"],
                            ("expert shape", rank, i, attr))
            table = folder/"source_digests.json"
            source = read(table)
            require(digest(table.read_bytes()) == row["source_table_sha256"]
                    and set(source) == owned_keys(spec, expected, run["mtp"])
                    and len(source) == row["num_tensors"], ("consumed source", rank))
            for k, v in source.items():
                require(sha(v) and source_hashes.setdefault(k, v) == v, ("conflicting source", k))
            rows.append(row)
        require(len(hosts) == len(pids) == physical*TP, ("worker collisions", offset))
    require(set(source_hashes) == {k for k in spec.keys if run["mtp"] or not k.startswith("mtp.")},
            "missing global source keys")
    summary = dict(logical_pp=pp, physical_pp_waves=segments, tp=TP, ep=EP, cp=1, sp=True,
                   segmented=len(segments) > 1, layers=depth, mtp=run["mtp"], reduced=run["reduced"],
                   manifest=run["manifest"], source_tensors=len(source_hashes),
                   input_sha256=run["input_sha256"],
                   all_sources_sha256=digest(json.dumps(source_hashes, sort_keys=True).encode()),
                   vendor_libraries=sorted({r["mhc"]["vendor_sha256"] for r in rows}))
    return cases, rows, summary


def array_file(path, raw):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), ("duplicate NPZ field", path))
        data = dict(f)
    for name, arr in data.items():
        require(arr.dtype.kind in "biuf" and (arr.size or name == "target_logprob")
                and np.isfinite(arr).all(), ("missing or nonfinite", path, name))
        relative = path.parts[-(3 if path.parent.name == "mtp" else 2):]
        raw["/".join(relative)+"/"+name] = (arr.shape, arr.dtype.str, array_hash(arr))
    return data


def check_layer(group, records, row, i, n, local_rows, start, aggregate, draft=False):
    leaf = str(i)
    comm = [r["comm"] for r in records]
    proof = routing(i, group, [c[leaf] for c in comm], n, local_rows)
    require(proof["blocks"] == 64 and proof["slots"] == n*K, ("expert dispatch", i))
    ids, hashes, tail = reconstruct(group, comm, i, n)
    require(tail == (local_rows*TP-n)*K and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
            ("invalid routed IDs", i))
    for record in records:
        q = record["project"][leaf]
        require(q["mc2"] and q["x_rows"] == local_rows and q["q_shape"] == [local_rows*TP, 6144]
                and q["kv_shape"] == [local_rows*TP, 8192] and q["rs_extent"] == ENVELOPE
                and q["rs_start"] == start and q["ag"] == "npu_all_gather_base_mm"
                and q["rs"] == "npu_mm_reduce_scatter_base", ("MC2 geometry", i))
        if not draft:
            require(q["kv_readback"] and q["kv_len"] == start+n and q["cached_prefix"] == start
                    and q["kv_layer_id"] == i-row["kv_layer_shift"] and q["kv_dtype"] == "BF16",
                    ("cache evidence", i))
    fields = ["attn_hin", "attn_hres", "attn_hpost", "attn_norm"]
    if not draft and i == row["layers"][0]:
        fields += ["mla_qkv", "mla_q_norm", "mla_kv_norm", "mla_q_up", "mla_kv_up", "mla_context"]
    fields.extend(("attn", "post_attn", "ffn_hin", "ffn_hres", "ffn_hpost", "ffn_norm",
                   "ids", "scores", "raw_scores", "gmm_in", "gmm_out", "routed", "shared", "ffn", "layer"))
    for stem in fields:
        key = f"{stem}_{i}"
        if stem in ("gmm_in", "gmm_out"):
            value = hashes[:, :, int(stem == "gmm_out"), :]
        else:
            axis = int(stem in ("mla_q_up", "mla_kv_up", "mla_context"))
            value = np.concatenate([rank[key] for rank in group], axis=axis)[:n]
        require(len(value) == n, ("lost rows", key))
        aggregate[key].update(np.ascontiguousarray(value))
    return dict(real=n*K, safe=proof["safe"], pad=tail, remote=proof["remote"],
                active=proof["active"], empty=proof["empty"])


def check_head(group, records, n, valid, draft=False):
    key = "mtp_" if draft else ""
    full = np.concatenate([x[key+"local_logits"] for x in group], axis=1)
    require(full.dtype == np.float32 and full.shape == (n, V)
            and np.any(full != 0, axis=1).all(), "invalid vocabulary")
    if not draft:
        exact(full, group[0]["logits"], "gathered logits")
    target = group[0][key+"target_logprob"]
    greedy = group[0][key+"greedy_logprob"]
    require(target.shape == (valid,) and greedy.shape == (n,) and
            target.dtype == greedy.dtype == np.float32, "invalid label count")
    for row, d in zip(group, records, strict=True):
        shard = row[key+"local_logits"]
        require(shard.shape == (n, V//TP) and shard.dtype == np.float32 and
                d["local_logits"] == array_hash(shard) and d["logits"] == array_hash(full)
                and d["logprob"] == array_hash(target) and d["greedy_logprob"] == array_hash(greedy),
                "head hash mismatch")
        exact(target, row[key+"target_logprob"], "target logprob ranks")
        exact(greedy, row[key+"greedy_logprob"], "greedy logprob ranks")
    return full, target, greedy


def check_api(response, base, case, values):
    prompt = len(case["tokens"])
    meta = response["meta_info"]
    inputs, outputs = meta["input_token_logprobs"], meta["output_token_logprobs"]
    require(len(inputs) == prompt and list(inputs[0][:2]) == [None, case["tokens"][0]]
            and [t[1] for t in inputs] == case["tokens"], "prompt API tokens")
    require(len(outputs) == len(case["decode"])+1 and [t[1] for t in outputs] == response["output_ids"]
            and all(type(t[1]) is int and 0 <= t[1] < V for t in outputs), "generated API tokens")
    output_scores = np.array([t[0] for t in outputs], dtype=np.float32)
    generated = values["logits"][prompt-1:]
    picked = generated[np.arange(len(outputs)), response["output_ids"]]
    greedy = diff(picked, generated.max(axis=1))
    # A value-only check accepts any maximizer on a tied row. The BF16 NPU
    # sampler uses the first vocabulary ID, including the last unconsumed step.
    greedy_ids = generated.argmax(axis=1).astype(np.int32)
    ids = diff(np.asarray(response["output_ids"], dtype=np.int32), greedy_ids)
    sampling = diff(output_scores, values["greedy_logprob"][prompt-1:])
    selected = [(i, v[0]) for i, v in enumerate(inputs[1:] + outputs[:-1])
                if v[1] == int(base["labels"][i])]
    ix = [x[0] for x in selected]
    api = diff(values["target_logprob"][ix], np.array([x[1] for x in selected], np.float32))
    return dict(greedy=greedy, greedy_ids=ids, sampling=sampling, same_token=api,
                last_sample=response["output_ids"][-1], last_argmax=int(greedy_ids[-1]),
                forced_other=len(base["labels"])-len(ix),
                passed=not any(x["different"] for x in (greedy, ids, sampling, api)))


def check_calls(record, layers):
    op = record["mhc"]
    require(op["mode"] == "vendor" and op["vendor_mapped"]
            and op["pre_calls"] == op["post_calls"] == 2*len(layers)
            and set(record["comm"]) == set(record["project"]) == set(map(str, layers)),
            "missing layer, MC2, EP or CMHC calls")


def check_handoff(root, name, tokens, row, record, rank_data):
    """Validate disk transfers on physical PP cuts only. Other links must be live PP."""
    incoming = row["physical_stage"] == 0 and row["stage"] > 0
    outgoing = row["physical_stage"]+1 == row["physical_pp"] and row["stage"]+1 < row["pp"]
    require(record["scheduler_only_head"] == outgoing, ("unscored wave head", row["rank"]))
    if not incoming and not outgoing:
        require(record["handoff"] == {}, ("unexpected disk boundary", row["rank"]))
        return
    edge = "in" if incoming else "out"
    producer = row["rank"]-TP if incoming else row["rank"]
    start, stop = record["start"], record["stop"]
    path = root/f"rank{producer}"/"handoff"/f"{name}.{start:04d}.npy"
    claim = boundary_claim(record["job"], name, producer, start, stop, record["mode"],
                           tokens, (stop-start+TP-1)//TP)
    receipt, words = resume(path, claim)
    require(record["handoff"] == {edge: receipt}, ("wrong residual receipt", producer, edge))
    expanded = np.left_shift(words.astype("<u4"), 16).view("<f4")
    exact(rank_data["pp_"+edge], expanded, ("BF16 disk transfer", producer, edge))


def case_audit(root, name, case, rows):
    run = read(root/"run.json")
    base = labels(case)
    n = len(base["tokens"])
    with np.load(root/f"{name}.labels.npz", allow_pickle=False) as frozen:
        for k, v in base.items():
            exact(frozen[k], v, ("labels", name, k))
    response = read(root/f"{name}.response.json")
    paths = sorted((root/"rank0").glob(f"{name}.*.json"))
    phases = check_steps([read(p) for p in paths], case, run["chunk"])
    # Partial waves have independent, unscored scheduler heads. Only the
    # terminal wave receives IDs from the vocabulary captured in response.
    for r in range(len(rows)-TP*run["physical_pp"], len(rows)):
        steps = [read(p) for p in sorted((root/f"rank{r}").glob(f"{name}.*.json"))]
        require(check_steps(steps, case, run["chunk"]) == phases, ("rank phases", r))
        check_sampled_inputs(steps, case, response["output_ids"])
    raw, aggregate, trace = {}, defaultdict(hashlib.sha256), []
    prior_slots, pieces, norms = {}, [], []
    for start, stop, mode in phases:
        real = stop-start
        local_rows = (real+TP-1)//TP
        step = f"{name}.{start:04d}"
        outgoing = []
        experts = {}
        for stage, begin in enumerate(range(0, len(rows), TP)):
            folder = [root/f"rank{r}" for r in range(begin, begin+TP)]
            details = [read(p/f"{step}.json") for p in folder]
            group = [array_file(p/f"{step}.npz", raw) for p in folder]
            row = rows[begin]
            for lane, (part, rec) in enumerate(zip(group, details, strict=True)):
                r = begin+lane
                require((rec["start"], rec["stop"], rec["mode"]) == (start, stop, mode)
                        and rec["job"] == run["job"] and rec["rank"] == r and not rec["pilot"]
                        and rec["natural"] == name.startswith("NAT_") and rec["reserved_rows"] == ENVELOPE
                        and rec["sp_padding"] == local_rows*TP-real and real <= rec["scheduled"] <= local_rows*TP,
                        ("unexpected schedule", r, step))
                check_calls(rec, row["layers"])
                check_handoff(root, name, base["tokens"], rows[r], rec, part)
                require(len(set(rec["slots"])) == len(rec["slots"]) == stop
                        and rec["slots"][:start] == prior_slots.get(r, []), ("slot continuity", r, step))
                prior_slots[r] = rec["slots"]
                for field in ("tokens", "positions"):
                    exact(part[field], base[field][start:stop], ("causal input", r, step, field))
                if stage:
                    require(rec["pp_in"] == outgoing[lane] == array_hash(part["pp_in"]), ("PP", r, step))
                if stage+1 < row["pp"]:
                    require(rec["pp_out"] == array_hash(part["pp_out"]), "PP output")
                    exact(part["pp_out"], part[f"layer_{row['layers'][-1]}"], ("producer", r, step))
            if not stage:
                aggregate["embed"].update(np.concatenate([x["embed"] for x in group])[:real])
            for i in row["layers"]:
                experts[i] = check_layer(group, details, row, i, real, local_rows, start, aggregate)
            if stage+1 < row["pp"]:
                outgoing = [d["pp_out"] for d in details]
            else:
                norm = np.concatenate([x["norm"] for x in group])[:real]
                aggregate["norm"].update(norm)
                norms.append(norm)
                pieces.append(check_head(group, details, real, real-int(stop == n)))
            del group
        trace.append(dict(start=start, stop=stop, mode=mode, experts=experts))
    values = dict(zip(("logits", "target_logprob", "greedy_logprob"),
                      (np.concatenate(a) for a in zip(*pieces)), strict=True))
    api = check_api(response, base, case, values)
    if name.startswith("NAT_"):
        require(response["output_ids"][:-1] == case["decode"], "natural trajectory changed")
    if run["mtp"]:
        dirs = [root/f"rank{r}"/"mtp" for r in range(len(rows)-TP, len(rows))]
        records = [read(p/f"{name}.json") for p in dirs]
        group = [array_file(p/f"{name}.npz", raw) for p in dirs]
        depth = sum(run["partition"])
        norm = np.concatenate(norms)[:-1]
        for rec, part in zip(records, group, strict=True):
            check_calls(rec, [depth])
            require(rec["mode"] == "teacher_forced_nextn_prefill" and rec["target_offset"] == 2
                    and rec["target_norm"] == array_hash(norm) and rec["job"] == run["job"], "NextN source")
            exact(part["mtp_shifted_ids"], np.pad(base["tokens"][1:], (0, ENVELOPE-n+1)), "shifted tokens")
        exact(np.concatenate([p["mtp_target_norm"] for p in group])[:n],
              np.concatenate(norms), "live target input")
        for field in ("mtp_embed", "mtp_enorm", "mtp_hnorm", "mtp_eh_proj"):
            aggregate[field].update(np.concatenate([x[field] for x in group])[:n-1])
        check_layer(group, records, rows[-1], depth, n-1, ENVELOPE//TP, 0, aggregate, draft=True)
        aggregate["mtp_final_layernorm"].update(np.concatenate([x["mtp_final_layernorm"] for x in group])[:n-1])
        full, scores, greedy = check_head(group, records, n-1, n-2, draft=True)
        values.update(mtp_logits=full, mtp_target_logprob=scores, mtp_greedy_logprob=greedy)
        with np.load(root/f"{name}.mtp.npz", allow_pickle=False) as captured:
            for key, val in dict(logits=full, target_logprob=scores, tokens=base["tokens"],
                                 shifted_tokens=base["tokens"][1:], positions=base["positions"][:-1],
                                 labels=base["labels"][1:], label_mask=base["label_mask"][1:],
                                 reply_mask=base["reply_mask"][1:], causal_mask=base["causal_mask"][:-1, :-1]).items():
                exact(captured[key], val, ("NextN output", key))
    canonical = {k: v.hexdigest() for k, v in aggregate.items()}
    canonical.update({k: array_hash(v) for k, v in values.items()})
    result = dict(tokens=n, valid_labels=n-1, valid_replies=int(base["reply_mask"].sum()),
                  nonfinite=0, steps=trace, api=api, physical_arrays=len(raw),
                  canonical=canonical, passed=api["passed"])
    return result, raw, values


def audit(root, other=None, phase=False):
    cases, rows, summary = topology(root)
    run = read(root/"run.json")
    if other is not None:
        require(root.resolve() != other.resolve(), "two independent directories required")
        cases2, rows2, summary2 = topology(other)
        run2 = read(other/"run.json")
        require(cases == cases2 and summary == summary2, "scope, inputs or weights differ")
        require(({run["chunk"], run2["chunk"]} == {-1, 128} if phase else run["job"] == run2["job"]),
                "unexpected comparison paths")
        require(any(r["pid"] != q["pid"] or r["hostname"] != q["hostname"]
                    for r, q in zip(rows, rows2, strict=True)), "duplicate evidence")
        for a, b in zip(rows, rows2, strict=True):
            require(all(a[k] == b[k] for k in ("code", "shapes", "expert_samples", "mhc", "source_table_sha256")),
                    ("changed implementation", a["rank"]))
    summary.update(passed=True, production_accepted=False, cross_framework_verified=False, cases={},
                   comparison="PD" if phase else ("A/A" if other is not None else "single"))
    seen = {}
    chunk_hit = False
    for name, case in cases.items():
        result, raw, values = case_audit(root, name, case, rows)
        sampled = read(root/f"{name}.response.json")["output_ids"]
        prefix = tuple(case["tokens"] + case["decode"])
        if prefix in seen:
            ref, prior_samples = seen[prefix]
            target = summary["cases"][ref]["canonical"]
            changed = [k for k, v in result["canonical"].items() if target.get(k) != v]
            if not same_sample_suffix(sampled, prior_samples):
                changed.append("sampled_ids")
            result["same_history"] = dict(reference=ref, changed=changed, passed=not changed)
            result["passed"] &= not changed
        else:
            seen[prefix] = name, sampled
        chunk_hit |= len(case["tokens"]) > 128
        if other is not None:
            other_result, other_raw, other_values = case_audit(other, name, case, rows2)
            require(result["canonical"].keys() == other_result["canonical"].keys(), "boundary coverage")
            changed = [k for k, v in result["canonical"].items() if v != other_result["canonical"][k]]
            if sampled != read(other/f"{name}.response.json")["output_ids"]:
                changed.append("sampled_ids")
            physical = [] if phase else [k for k in sorted(raw.keys() | other_raw.keys())
                                         if raw.get(k) != other_raw.get(k)]
            result["comparison"] = dict(
                changed=changed, first_boundary=next(iter(changed), None),
                physical_differences=None if phase else len(physical), examples=physical[:5],
                scores={k: diff(v, other_values[k]) for k, v in values.items()},
                other_api=other_result["api"], other_steps=[(s["start"], s["stop"], s["mode"])
                    for s in other_result["steps"]])
            result["passed"] &= other_result["passed"] and not changed and not physical
        summary["cases"][name] = result
        summary["passed"] &= result["passed"]
        print("SG_CASE", name, result["passed"], result["valid_labels"], flush=True)
    require(not phase or chunk_hit, "no prompt actually crossed the 128-token chunk boundary")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    alt = p.add_mutually_exclusive_group()
    alt.add_argument("--repeat", type=Path, help="same scope, trajectory and physical schedule")
    alt.add_argument("--phase", type=Path, help="opposite chunk mode, same logical rows")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "new output required")
    report = audit(args.run, args.phase or args.repeat, args.phase is not None)
    write(args.out, report)
    print("SG_AUDIT", report["passed"], report["comparison"], report["physical_pp_waves"])
    raise SystemExit(0 if report["passed"] else 1)
