"""Independent train-mode GPTModel execution with native MC2, SP, EP and CMHC."""
from pathlib import Path
import time

import mindspore as ms
from mindspore import mint
import numpy as np

import cmhc_hooks as mhc
from x4_bind import build, memory
from x4_loss_compat import native_mtp_scale
from x4_layout import TP, V, ENVELOPE, require, array_hash, write, labels
from x4_mesh import ROWS, STATE_SHAPE
import x4_relay as relay
from x4_weights import FullBank


def save_npz(path, **values):
    with Path(path).open("xb") as out:
        np.savez(out, **values)


def score(projection, gather, base, capture, meta, path, *, mtp=False):
    """Gather actual vocabulary shards and score target t+1 or the MTP target t+2."""
    require(projection.dtype == ms.float32 and tuple(projection.shape) == (ENVELOPE, V//TP),
            ("unexpected projected vocabulary shard", projection.shape, projection.dtype))
    count = len(base["tokens"]) - int(mtp)
    require(count >= 2, "no valid targets")
    distributed = gather(projection).reshape(TP, ENVELOPE, V//TP).transpose(1, 0, 2)
    complete = distributed.reshape(ENVELOPE, V)[:count].contiguous()
    probs = ms.ops.log_softmax(complete, axis=-1)
    targets = base["labels"][int(mtp):]
    values = ms.ops.gather_d(probs[:-1], 1, ms.Tensor(targets[:, None], ms.int32))
    greedy = ms.ops.ReduceMax()(probs, -1).asnumpy().reshape(-1).copy()
    lp = values.asnumpy().reshape(-1).copy()
    logits = complete.asnumpy().copy()
    shard = projection.asnumpy()[:count].copy()
    require(lp.shape == (count-1,) and greedy.shape == (count,) and logits.shape == (count, V) and
            all(z.dtype == np.float32 and np.isfinite(z).all() for z in (lp, greedy, logits, shard)),
            "nonfinite or empty scores")
    lane = capture.info["lane"]
    require(array_hash(logits[:, lane*(V//TP):(lane+1)*(V//TP)]) == array_hash(shard),
            "vocabulary shard mismatch")
    prefix = "mtp_" if mtp else ""
    capture.data[prefix+"local_logits"] = shard
    capture.data[prefix+"target_logprob"] = lp
    capture.data[prefix+"greedy_logprob"] = greedy
    meta.update(logits=array_hash(logits), logprob=array_hash(lp), raw_lm_head=True,
                greedy_logprob=array_hash(greedy), local_logits=array_hash(shard),
                valid_labels=len(lp), valid_replies=int(base["reply_mask"][int(mtp):].sum()),
                nonfinite=0, target_offset=2 if mtp else 1)
    if lane == 0:
        if mtp:
            save_npz(path, tokens=base["tokens"], shifted_tokens=base["tokens"][1:],
                     positions=base["positions"][:-1], labels=targets,
                     label_mask=base["label_mask"][1:], reply_mask=base["reply_mask"][1:],
                     causal_mask=base["causal_mask"][:-1, :-1], logits=logits, target_logprob=lp)
        else:
            save_npz(path, **base, logits=logits, target_logprob=lp)


def receive(root, info, group, capture, name, meta):
    if info["stage"] == 0:
        return None
    if info["physical_stage"] == 0:
        state, evidence = relay.load(root, info, name)
        value = ms.Tensor(state, dtype=ms.bfloat16)
        meta["incoming"] = evidence
    else:
        value = mint.zeros(STATE_SHAPE, dtype=ms.bfloat16)
        mint.distributed.irecv(value, src=info["physical_rank"]-TP, group=group).wait()
        meta["incoming"] = dict(physical_pp_link=True, src=info["physical_rank"]-TP,
                                dst=info["physical_rank"], dtype="BF16")
    capture.save("pp_in", value)
    meta["pp_in"] = array_hash(capture.data["pp_in"])
    if not meta["incoming"]["physical_pp_link"]:
        require(meta["incoming"]["expanded_sha256"] == meta["pp_in"], "BF16 re-import")
    return value


def send(root, info, group, capture, name, meta, output):
    require(tuple(output.shape) == STATE_SHAPE and output.dtype == ms.bfloat16, "pipeline residual")
    if info["physical_stage"] + 1 < info["physical_pp"]:
        mint.distributed.isend(output.contiguous(), dst=info["physical_rank"]+TP, group=group).wait()
        meta["outgoing"] = dict(physical_pp_link=True, src=info["physical_rank"],
                                dst=info["physical_rank"]+TP, dtype="BF16")
    capture.save("pp_out", output)
    meta["pp_out"] = array_hash(capture.data["pp_out"])
    if info["physical_stage"] + 1 == info["physical_pp"]:
        meta["outgoing"] = relay.store(root, info, name, capture.data["pp_out"])


def finish_head(root, info, gather, capture, name, meta, output, base):
    require(len(capture.heads) == 1 + int(info["mtp"]) and
            len(capture.loss_calls) == int(info["mtp"]) + int(info["native_loss"]), "head path count")
    if info["native_loss"]:
        require(capture.loss_calls[-1]["labels"] == array_hash(capture.data["target_ids"]),
                "wrong primary loss labels")
        projection = capture.heads[-1]
    else:
        projection = output
        require(array_hash(projection.asnumpy()) == array_hash(capture.heads[-1].asnumpy()),
                "GPTModel result differs from its own head")
    score(projection, gather, base, capture, meta, root / (name+".npz"))
    if info["mtp"]:
        meta["mtp_head"] = {}
        score(capture.heads[0], gather, base, capture, meta["mtp_head"],
              root / (name+".mtp.npz"), mtp=True)


def run(args, info, mesh, dst, cases):
    bank = FullBank(args.model, args.manifest_sha256, args.reduced)
    if args.mtp:
        require(all(len(labels(c)["tokens"]) >= 3 for c in cases.values()), "MTP needs three tokens")
    net, capture = build(args, info, mesh, bank, dst)
    group = mesh["pp"].get_group()
    gather = ms.ops.AllGather(group=mesh["tp"].get_group())
    mint.distributed.barrier()
    for name, case in cases.items():
        started = time.monotonic()
        base = labels(case)
        n = len(base["tokens"])
        padded = np.pad(base["tokens"], (0, ENVELOPE - n))
        mask = np.pad(base["label_mask"], (0, ENVELOPE - n + 1))
        target = np.pad(base["labels"], (0, ENVELOPE - n + 1), constant_values=-100)
        meta = dict(count=n, padded=ENVELOPE, sp_rows=ROWS, prompt_length=len(case["tokens"]),
                    input_sha256=array_hash(padded), label_sha256=array_hash(target),
                    mask_sha256=array_hash(mask), independent=True)
        capture.reset()
        before = mhc.start()
        state = receive(args.out, info, group, capture, name, meta)
        with native_mtp_scale(info["mtp"], meta):
            output = net(input_ids=ms.Tensor(padded[None], ms.int32), decoder_input=state,
                         labels=ms.Tensor(target[None], ms.int32), loss_mask=ms.Tensor(mask[None], ms.float32))
        if not net.post_process:
            send(args.out, info, group, capture, name, meta, output)
        else:
            finish_head(args.out, info, gather, capture, name, meta, output, base)
        ms.runtime.synchronize()
        capture.validate(padded, target, mask)
        meta.update(pp_hash=meta["pp_in"] if info["stage"] else meta["pp_out"],
                    comm=capture.comm, mc2_calls=list(capture.calls), loss_calls=capture.loss_calls,
                    mhc=mhc.finish(before, info["executed_layers"]), source_layout=capture.raw,
                    elapsed_s=time.monotonic()-started)
        require(meta["mhc"]["vendor_mapped"], "CMHC DSO absent from MS process")
        info["cases"][name] = meta
        save_npz(dst / (name+".npz"), **capture.data)
        memory(info, "after_"+name)
        write(dst / "topology.json", info)
        print("DONE", name, info["rank"], meta["elapsed_s"], flush=True)
        del output, state
    bank.validate_unchanged()
    ms.runtime.synchronize()
