"""Fail-closed inspection of the independent MS and SG rank captures."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from contract import (WORLD, TP, EP, H, V, E, K, CONFIG, MANIFEST, members,
                      array_hash, labels, read, write, load_cases, trajectory, envelope)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def rank_arrays(root, name):
    with ThreadPoolExecutor(max_workers=4) as workers:
        return list(workers.map(read_npz, [root / f"rank{r}" / name for r in range(WORLD)]))


def same(a, b, label):
    require(a.shape == b.shape and a.dtype == b.dtype and array_hash(a) == array_hash(b), label)


def diff(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype and a.size > 0,
            ("incompatible", a.shape, b.shape, a.dtype, b.dtype))
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite")
    aa = a.view("u4") if a.dtype == np.float32 else a
    bb = b.view("u4") if b.dtype == np.float32 else b
    delta = aa != bb
    different = int(delta.sum())
    entry = dict(count=a.size, different=different, max_abs=0.0, first=None)
    if different:
        idx = np.unravel_index(int(delta.argmax()), delta.shape)
        entry.update(first=list(map(int, idx)), left=float(a[idx]), right=float(b[idx]),
                     max_abs=float(np.max(np.abs(a-b))))
    return entry


def topology(root, ms):
    require((root / "status.txt").read_text().strip() == "complete", "unfinished launch")
    require((root / "head.txt").read_text().strip() == "daa3228f13f496b54f5a7496f1fb54ef22443aa4",
            "base commit")
    require({x.name for x in root.glob("rank*") if x.is_dir()} ==
            {f"rank{r}" for r in range(WORLD)}, "missing or extra rank")
    ranks = [read(root / f"rank{r}" / "topology.json") for r in range(WORLD)]
    for r, row in enumerate(ranks):
        for k, v in members(r).items():
            if k == "efsdp" and not ms:
                continue
            require(row[k] == v, ("mesh", r, k, row[k], v))
        require(row["manifest"] == MANIFEST and row["config"] == CONFIG and not row["mtp"],
                ("checkpoint", r))
        if ms:
            require(row["training"] is True, "not training")
        else:
            require(row["loaded"] and not row["fast_input_logprobs"], "SG loading/score mode")
        for i in row["layers"]:
            shapes = [x[0] for key, x in row["shapes"].items()
                      if f"layers.{i}." in key and ".experts." in key]
            for shape in (([96, H, 4096], [96, 2048, H]) if ms else
                          ([96, 4096, H], [96, H, 2048])):
                require(shape in shapes, ("expert shards", r, i, shape, shapes))
    require(sorted(x["device"] for x in ranks) == list(range(WORLD)), "device identity")
    require(len(set(x["pid"] for x in ranks)) == WORLD, "rank identities")
    require(len(set(x["mc2"] for x in ranks)) == 1, "mixed MC2")
    return ranks


def routing(layer, data, comm, n, s):
    # Independently reconstruct the dispatch from the rank-local TopK output.
    # Keep safe rows (384*8 slots), SP tail rows and real tokens separate.
    require(len(data) == len(comm) == EP and n > 0 and s >= (n + TP - 1)//TP, "rank count")
    ids = [a[f"ids_{layer}"] for a in data]
    require(all(v.shape == (s, K) and v.min() >= 0 and v.max() < E for v in ids), "routing ID")
    hist = np.stack([np.bincount(x.reshape(-1), minlength=E) for x in ids])
    hist[0] += K
    counts = hist.reshape(EP, EP, E//EP)
    matrix = counts.sum(axis=2)
    for lane, c in enumerate(comm):
        require(lane == c["ep_rank"] and c["safe"] == (E if lane == 0 else 0)
                and c["combined"] is True, ("safe/combine", layer, lane))
        require(c["send"] == matrix[lane].tolist() and c["recv"] == matrix[:, lane].tolist(),
                ("A2A", layer, lane))
        require(c["ends"] == counts[:,lane].sum(axis=0).cumsum().tolist(),
                ("expert counts", layer, lane))
        require(c["chunks"] == counts[:,lane].T.reshape(-1).tolist(),
                ("source order", layer, lane))
        if "blocks" in c:
            expected = []
            local_end = counts[:, lane].sum(axis=0).cumsum()
            start = 0
            for a in range(0, E//EP, 6):
                b = a + 6
                first = lane * (E//EP)
                stop = int(local_end[b-1])
                expected.append(dict(owner64=(first+a)//6, experts=[first+a, first+b],
                                     first=start, end=stop, ends=(local_end[a:b]-start).tolist()))
                start = stop
            require(c["blocks"] == expected, ("six expert slices", layer, lane))
    require(len(set("blocks" in c for c in comm)) == 1, "mixed expert layout")
    real = np.concatenate(ids, axis=0)[:n]
    active = np.bincount(real.ravel(), minlength=E)
    require(active.sum() == K*n, "lost slots")
    owner = (real // (E//EP))
    remote = (owner != (np.arange(n) // s)[:, None]).sum()
    return dict(slots=int(active.sum()), remote=int(remote), sp_tail=(s*TP-n)*K,
                safe=E*K, active=int(np.count_nonzero(active)), empty=int((active == 0).sum()),
                by_expert=active.tolist(), matrix=matrix.tolist(),
                blocks=64 if "blocks" in comm[0] else 0,
                six_expert_counts=active.reshape(64, 6).sum(axis=1).tolist())


def compose(data, details, n, fixed=0):
    s = envelope(n, fixed)//TP
    out = {}
    ledger = {}
    for stage in range(2):
        group = data[stage*TP:(stage+1)*TP]
        meta = details[stage*TP:(stage+1)*TP]
        for i in range(stage*4, stage*4 + 4):
            ledger[i] = routing(i, group, [x["comm"][str(i)] for x in meta], n, s)
        for k in group[0]:
            if k.startswith(("mla_", "attn_", "post_attn_", "ids_", "scores_", "ffn_",
                             "routed_", "shared_", "layer_")) or k in ("embed", "norm","pp_in","pp_out"):
                axis = 1 if k.startswith(("mla_q_up_", "mla_kv_up_", "mla_context_")) else 0
                out[k] = np.concatenate([x[k] for x in group], axis=axis)[:n]
                require(out[k].shape[0] == n and np.isfinite(out[k]).all(), ("boundary", k))
    for r in range(TP):
        same(data[r]["pp_out"], data[r+TP]["pp_in"], ("PP", r))
        require(array_hash(data[r]["pp_out"]) == details[r]["pp_hash"] == details[r+TP]["pp_hash"],
                ("PP hash", r))
        same(data[TP]["target_logprob"], data[TP+r]["target_logprob"], ("score", r))
    same(out["pp_out"], out["pp_in"], "PP reassembly")
    same(out["layer_3"], out["pp_out"], "PP producer")
    out["logits"] = np.concatenate([a["local_logits"] for a in data[TP:]], axis=1)
    out["target_logprob"] = data[TP]["target_logprob"]
    out["greedy_logprob"] = data[TP]["greedy_logprob"]
    require(out["greedy_logprob"].shape == (n,) and out["greedy_logprob"].dtype == np.float32
            and np.isfinite(out["greedy_logprob"]).all(), "invalid greedy score")
    for a, c in zip(data[TP:], details[TP:]):
        same(a["greedy_logprob"], out["greedy_logprob"], "greedy rank disagreement")
        require(c["raw_lm_head"] and a["local_logits"].shape == (n, V//TP)
                and a["local_logits"].dtype == np.float32
                and array_hash(a["local_logits"]) == c["local_logits"]
                and array_hash(a["greedy_logprob"]) == c["greedy_logprob"], "rank local projection")
    require(out["logits"].shape == (n,V) and out["logits"].dtype == np.float32
            and np.isfinite(out["logits"]).all() and np.any(out["logits"] != 0, axis=1).all(),
            "vocab")
    for c in details[TP:]:
        require(array_hash(out["logits"]) == c["logits"]
                and array_hash(out["target_logprob"]) == c["logprob"], "digest")
    return out, ledger


def get_ms(root, case, key, ranks):
    base = labels(case)
    n = len(base["tokens"])
    top = read_npz(root / f"{key}.npz")
    for k, v in base.items():
        same(top[k], v, k)
    data = rank_arrays(root, f"{key}.npz")
    details = [row["cases"][key] for row in ranks]
    for r, (a, m) in enumerate(zip(data, details)):
        require(m["count"] == n and m["padded"] == m["sp_rows"]*TP and
                m["padded"] == envelope(n, ranks[r].get("envelope", 0)), ("length", r))
        require(all(("blocks" in q) == ranks[r].get("tile_six", False)
                    for q in m["comm"].values()), "MS expert block coverage")
        if ranks[r]["mc2"]:
            expected = {f"{i}.{name}" for i in ranks[r]["layers"] for name in
                        ("linear_qb", "linear_kvb", "linear_proj")}
            calls = m["mc2_calls"]
            require(len(calls) == len(expected) and {q["tag"] for q in calls} == expected
                    and all(not q["nonfinite"] for q in calls), ("missing MC2 evidence", r))
        for field, raw, fill in (("input_ids", "tokens", 0), ("loss_mask", "label_mask", 0),
                                  ("target_ids", "labels", -100)):
            seq = base[raw]
            same(a[field], np.pad(seq, (0, m["padded"]-len(seq)),constant_values=fill), field)
    out, ledger = compose(data, details, n, ranks[0].get("envelope", 0))
    for k in ("logits", "target_logprob"):
        same(out[k], top[k], k)
    return out, [ledger]


def get_sg(root, case, key):
    base = labels(case)
    n = len(base["tokens"])
    frozen = read_npz(root / f"{key}.labels.npz")
    for k, v in base.items():
        same(frozen[k], v, k)
    settings = read(root / "run.json")
    steps, ledger, modes = [], [], []
    prev_slots = []
    pos = 0
    for file in sorted((root / "rank0").glob(f"{key}.*.json")):
        details = [read(root / f"rank{r}" / file.name) for r in range(WORLD)]
        data = rank_arrays(root, file.with_suffix(".npz").name)
        end = details[0]["stop"]
        mode = details[0]["mode"]
        require(mode in ("prefill", "decode") and end > pos and end <= n
                and (mode == "decode") == (pos >= len(case["tokens"]))
                and (end == pos+1 if mode == "decode" else end <= len(case["tokens"])),
                ("mode", key, pos, end, mode))
        require(len(prev_slots) in (0, WORLD), "bad KV proof")
        for r, (a, d) in enumerate(zip(data, details)):
            require(d["start"] == pos and d["stop"] == end and d["mode"] == mode, "step")
            require(d["natural"] == key.startswith("NAT_"), "forcing metadata")
            require(all(("blocks" in q) == settings.get("tile_six", False)
                        for q in d["comm"].values()), "SG expert block coverage")
            extent = envelope(n, settings.get("envelope", 0))
            s = (end - pos + TP - 1)//TP
            require(d["sp_padding"] == s*TP-(end-pos) and end-pos <= d["scheduled"] <= s*TP,
                    "scheduler extent")
            require(d["reserved_rows"] == (extent if settings["reserve"] else None), "RS reservation")
            require(set(d["project"]) == set(map(str, members(r)["layers"])), "missing projection")
            for q in d["project"].values():
                require(q["mc2"] == settings["mc2"] and q["x_rows"] == s
                        and q["q_shape"] == [s*TP, 6144] and q["kv_shape"] == [s*TP, 8192]
                        and q["rs_extent"] == (extent if settings["reserve"] else s*TP)
                        and q["rs_start"] == (pos if settings["reserve"] else 0),
                        ("projection mode", r, q))
            require(len(d["slots"]) == len(set(d["slots"])) == end and
                    (pos == 0 or d["slots"][:pos] == prev_slots[r]), "cache continuity")
            for k in ("positions", "tokens"):
                same(a[k], base[k][pos:end], ("token identity", k))
        prev_slots = [d["slots"] for d in details]
        chunk, trace = compose(data, details, end - pos)
        same(chunk["logits"], data[TP]["logits"], "SG projection")
        steps.append(chunk)
        ledger.append(trace)
        modes.append(dict(start=pos, end=end, mode=mode))
        pos = end
    require(pos == n and sum(d["mode"] == "decode" for d in modes) == len(case["decode"]),
            ("incomplete", key, pos, n))
    out = {k: np.concatenate([v[k] for v in steps], axis=0) for k in steps[0]}
    require(out["target_logprob"].shape == (n-1,), "wrong label count")
    return out, ledger, modes


def compare_greedy(response, case, ms, sg):
    # The engine samples its own token at every step, even in a teacher-forced
    # run. Check each of those answers, including the final one without a label.
    start = len(case["tokens"]) - 1
    rows = response["meta_info"]["output_token_logprobs"]
    require(len(rows) == len(case["decode"])+1, "sample count")
    require(all(type(t[1]) is int and 0 <= t[1] < V and np.isfinite(t[0])
                for t in rows), "invalid sample")
    ids = np.array([t[1] for t in rows], dtype=np.int32)
    values = np.array([t[0] for t in rows], dtype=np.float32)
    out = dict(rows=len(ids), tokens=ids.tolist(), api=values.tolist())
    for side, src in (("ms", ms), ("sg", sg)):
        logits = src["logits"][start:]
        chosen = logits[np.arange(len(ids)), ids]
        out[side] = dict(maximum=diff(logits.max(axis=1), chosen),
                         logprob=diff(src["greedy_logprob"][start:], values))
    out["passed"] = all(not out[s][k]["different"] for s in ("ms", "sg")
                        for k in ("maximum", "logprob"))
    return out


def compare_api(response, case, ms, sg):
    p = len(case["tokens"])
    meta = response["meta_info"]
    first = meta["input_token_logprobs"]
    second = meta["output_token_logprobs"]
    seq = trajectory(case)
    require(len(first) == p and first[0][:2] == [None, int(seq[0])], "input metadata")
    require(len(second) == len(seq)-p+1 and [t[1] for t in second] == response["output_ids"],
            "sample metadata")
    entries, wrong = [], []
    for i in range(1, len(seq)):
        value, token = (first[i] if i < p else second[i-p])[:2]
        require(np.isfinite(value), "API nonfinite")
        if int(seq[i]) != token:
            require(i >= p, "prompt id changed")
            wrong.append(dict(pos=i, forced=int(seq[i]), selected=token))
            continue
        entries.append([i, token, float(ms[i-1]), float(sg[i-1]), float(np.float32(value))])
    require(entries, "no comparable API labels")
    x = np.asarray(entries, dtype=np.float32)
    return dict(valid=len(x), other=wrong, ms=diff(x[:,2], x[:,4]), sg=diff(x[:,3], x[:,4]),
                rows=entries)


def order():
    yield "embed"
    for i in range(8):
        yield f"attn_norm_{i}"
        if i in (0,4):
            for name in ("qkv", "q_norm", "kv_norm", "q_up", "kv_up", "context"):
                yield f"mla_{name}_{i}"
        for name in ("attn", "post_attn", "ffn_norm", "ids", "scores", "routed",
                     "shared", "ffn", "layer"):
            yield f"{name}_{i}"
        if i == 3:
            yield "pp_out"
            yield "pp_in"
    yield "norm"
    yield "logits"
    yield "target_logprob"
    yield "greedy_logprob"


def pair(x, y):
    result = {}
    first = None
    for k in order():
        val = diff(x[k], y[k])
        if first is None and val["different"]:
            first = dict(boundary=k, **val)
        result[k] = val
    return dict(first=first, passed=first is None, boundaries=result)


def fixed_summary(a):
    return {k: array_hash(v) for k, v in a.items()}


def check(ms, sg, out, all_prefixes=False):
    out.mkdir(exist_ok=False, parents=True)
    train = topology(ms, True)
    engine = topology(sg, False)
    require(train[0]["mc2"] == engine[0]["mc2"] == read(sg / "run.json")["mc2"], "MC2 mismatch")
    fixed = read(sg / "run.json").get("envelope", 0)
    require(all(r.get("envelope", 0) == fixed for r in train), "envelope mismatch")
    tiled = read(sg / "run.json").get("tile_six", False)
    require(all(r.get("tile_six", False) == tiled for r in train + engine), "tile mismatch")
    for r in range(WORLD):
        x, y = train[r]["expert_samples"], engine[r]["expert_samples"]
        require(x == y and len(x) == 8 and all(len(a) == 96 for a in x.values()),
                ("loaded expert samples", r))
    cases = load_cases(sg / "trajectory.json")
    ref = load_cases(ms / "trajectory.json")
    require(cases == ref, "different trajectory sets")
    if all_prefixes:
        from all_prefixes import SharedPrefixes
        require(fixed, "all-prefix comparison requires a fixed capacity")
        audit = SharedPrefixes(cases,order())
    for rank in train:
        require(set(rank["cases"]) == set(cases), "missing rank case")
    report = dict(mc2=bool(train[0]["mc2"]), tile_six=tiled, envelope=fixed, ms=ms.name, sg=sg.name, cases={}, pairs={})
    fingerprints, prefixes = {}, {}
    for k, c in cases.items():
        require(c == ref[k], "frozen cases mismatch")
        require(not (out / f"{k}.json").exists(), "case report already exists")
        a, ledger = get_ms(ms, c, k, train)
        b, other, modes = get_sg(sg, c, k)
        if all_prefixes:
            audit.add(k,a,b)
        comp = pair(a, b)
        lp, lt = a["target_logprob"], b["target_logprob"]
        response = read(sg / f"{k}.response.json")
        api = compare_api(response, c, lp, lt)
        greedy = compare_greedy(response, c, a, b)
        if k.startswith("NAT_"):
            require(not api["other"] and c["decode"] == response["output_ids"][:-1],
                    "unforced sample changed")
        reply = labels(c)["reply_mask"].astype(bool)
        rc = diff(lp[reply], lt[reply]) if reply.any() else None
        row = dict(passed=comp["passed"] and greedy["passed"]
                   and not api["ms"]["different"] and not api["sg"]["different"],
                   greedy_ok=greedy["passed"], greedy_count=greedy["rows"],
                   first=comp["first"], modes=modes, api=api["valid"], others=len(api["other"]),
                   api_diff=api["ms"]["different"], logits=comp["boundaries"]["logits"],
                   target=comp["boundaries"]["target_logprob"], reply=rc)
        report["cases"][k] = row
        fingerprints[k] = dict(ms=fixed_summary(a), sg=fixed_summary(b))
        for stem in ("A", "H", "F"):
            if k in (stem, "MORE_"+stem, "NAT_"+stem, "PROMPT_"+stem) and stem in cases:
                require(cases[stem]["tokens"] == c["tokens"], "different prompt IDs")
                p = len(c["tokens"])
                prefixes[k] = {side: {v: array_hash(src[v][:p-int(v=="target_logprob")])
                                     for v in order()} for side, src in (("ms",a),("sg",b))}
        # Prefix-only length sweep. Include all logits of the final row,
        # while dropping its unavailable next-token target on both sides.
        if k == "F" or k.startswith("CUT_"):
            for name in [q for q in cases if q.startswith("CUT_")]:
                if k != "F" and k != name:
                    continue
                require("F" in cases and name[4:].isdecimal(), "missing prefix source")
                size = int(name[4:])
                require(size == len(trajectory(cases[name])), "prefix extent")
                same(trajectory(cases["F"])[:size], trajectory(cases[name]), "prefix tokens")
                pos = f"prefix{size}" if k=="F" else f"prefix{size}_subset"
                prefixes[pos] = {side: {v: array_hash(src[v][:size-int(v=="target_logprob")])
                                       for v in order()} for side,src in (("ms",a),("sg",b))}
        print("CASE", k, row["passed"], greedy["passed"], row["first"], row["logits"], row["target"], row["api_diff"], flush=True)
        write(out / f"{k}.json", dict(**comp, api=api, greedy=greedy, modes=modes, ms=ledger, sg=other,
                                       ms_scores=lp.tolist(), sg_scores=lt.tolist(),
                                       labels=labels(c)["labels"].tolist(), reply_mask=reply.astype(int).tolist()))
        del a, b
    pairs = [("A","A2")] + [(k[:-5], k) for k in cases if k.endswith("_full")]
    for x, y in pairs:
        if x not in cases or y not in cases:
            continue
        same(trajectory(cases[x]), trajectory(cases[y]), "identity pair")
        for side in ("ms","sg"):
            different = [k for k in order() if fingerprints[x][side][k] != fingerprints[y][side][k]]
            report["pairs"][f"{side}-{x}-{y}"] = different
    report["common_prompt"] = {}
    for candidate in sorted(prefixes):
        if "_" not in candidate:
            continue
        stem = candidate.split("_",1)[0 if candidate.startswith("prefix") else 1]
        require(stem in prefixes, "missing base prompt")
        for side in ("ms", "sg"):
            base, trial = prefixes[stem][side], prefixes[candidate][side]
            changed = [v for v in order() if base[v] != trial[v]]
            report["common_prompt"][f"{side}-{stem}-{candidate}"] = changed
    if "A" in cases and "E" in cases:
        u = trajectory(cases["A"])
        v = trajectory(cases["E"])
        i = int(np.flatnonzero(u != v)[0])
        for side in ("ms","sg"):
            def logits(key):
                if side == "ms":
                    return read_npz(ms / f"{key}.npz")["logits"]
                return get_sg(sg, cases[key], key)[0]["logits"]
            a, b = logits("A"), logits("E")
            same(a[:i], b[:i], "future leakage")
            require(diff(a[i:], b[i:])["different"], "insensitive negative control")
            report[f"negative_{side}"] = dict(changed_token=i, logits=diff(a,b))
    report["passed"] = all(r["passed"] for r in report["cases"].values()) and not any(report["pairs"].values())
    # The length-dependent mode is checked at fixed budget. Only a fixed
    # envelope can claim the stronger cross-budget common-prefix property.
    report["budget_invariant"] = (not any(report["common_prompt"].values())
                                  if report["common_prompt"] else None)
    if fixed:
        require(report["common_prompt"], "missing cross-budget control")
        report["passed"] &= report["budget_invariant"]
    if all_prefixes:
        report["all_prefixes"] = audit.save(out)
        report["passed"] &= report["all_prefixes"]["passed"]
    write(out / "prefixes.json", prefixes)
    write(out / "fingerprints.json", fingerprints)
    write(out / "summary.json", report)
    print("PASS" if report["passed"] else "FAIL", report["pairs"])
    return report["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("ms", "sg", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--all-prefixes", action="store_true")
    args = p.parse_args()
    raise SystemExit(0 if check(args.ms, args.sg, args.out, args.all_prefixes) else 1)
