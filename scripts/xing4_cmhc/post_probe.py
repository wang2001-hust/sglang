"""Run the shared MhcPost subpath on fresh, independent synthetic operands.

This is a shape and layout diagnostic. It neither exercises PreCmhc nor claims
model alignment. Run once per backend, sequentially, then use the 'compare' mode.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np

WIDTH, STREAMS = 7168, 4
ROWS = (1, 2, 3, 4, 8, 9, 10, 16, 32, 33, 41, 42, 48)


def operands(rows):
    # Dyadic BF16 inputs prevent framework casts from changing test vectors.
    rng = np.random.Generator(np.random.PCG64(123 + rows))
    n = STREAMS
    x = rng.integers(-128, 128, (rows, 1, n, WIDTH), dtype=np.int16).astype(np.float32) / 128
    h = rng.integers(-128, 128, (rows, 1, WIDTH), dtype=np.int16).astype(np.float32) / 64
    # Non-symmetric mixture of permutations. Transposing twice is observable.
    res = np.zeros((rows, 1, n, n), np.float32)
    for i in range(rows):
        res[i, 0] = (np.eye(n, dtype=np.float32) + np.roll(np.eye(n, dtype=np.float32),
                     1 if i % 2 == 0 else 3, axis=1) * 3) / 4
    post = rng.integers(1, 63, (rows, 1, n), dtype=np.int16).astype(np.float32) / 32
    return x, res, h, post


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def init(backend):
    require(os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0", "single operator probe expects card 0")
    if backend == "ms":
        import mindspore as ms
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
        from mindspore.device_context.ascend.op_tuning import aclnn_cache
        aclnn_cache(enable_global_cache=False, cache_queue_length=0)
        from hyper_parallel.custom_ops.experimental import npu_mhc_post

        def call(data):
            args = [ms.Tensor(a, ms.bfloat16 if i in (0, 2) else ms.float32)
                    for i, a in enumerate(data)]
            output = npu_mhc_post(*args)
            require(output.dtype == ms.bfloat16 and output.shape == args[0].shape, "MS output")
            return output.astype(ms.float32).asnumpy().copy()
        return call, {"package": "mindspore", "version": ms.__version__, "op": npu_mhc_post.__module__}
    import torch
    import torch_npu
    torch.npu.set_device(0)
    from sglang.srt.layers.telechat_npu import get_telechat_op
    op = get_telechat_op("npu_mhc_post")
    require(op is not None and (op is getattr(torch_npu, "npu_mhc_post", None)
            or op is getattr(torch.ops.npu, "npu_mhc_post", None)), "missing native Torch post")

    def call(data):
        # TeleChatHyperConnection flattens batch dimension one on the SG side.
        args = [torch.from_numpy(a[:, 0]).to(device="npu:0",
                dtype=torch.bfloat16 if i in (0, 2) else torch.float32) for i, a in enumerate(data)]
        with torch.no_grad():
            output = op(*args)
            require(output.dtype == torch.bfloat16 and output.shape == args[0].shape, "SG output")
            return output.float().cpu().numpy().copy().reshape(data[0].shape)
    return call, {"package": "torch_npu", "version": torch_npu.__version__,
                  "op": getattr(op, "__name__", "npu_mhc_post")}


def run(path, backend):
    require(not path.exists(), "output exists")
    path.mkdir()
    call, meta = init(backend)
    meta.update(backend=backend, op_name="npu_mhc_post", shape_rows=ROWS,
                cann_home=os.getenv("ASCEND_HOME_PATH"), pre_cmhc=False, cases={})
    for rows in ROWS:
        data = operands(rows)
        x = call(data)
        other = call(data)
        require(np.isfinite(x).all() and x.tobytes() == other.tobytes(), ("nonrepeatable", rows))
        require(not np.any(x.view(np.uint32) & 65535), "not BF16")
        meta["cases"][str(rows)] = {"operands": [digest(a) for a in data], "out": digest(x),
                                    "elements": x.size, "repeats": 2}
        with (path / f"{rows}.npy").open("xb") as f:
            np.save(f, x, allow_pickle=False)
        print("POST", backend, rows, x.shape, x.size, flush=True)
    (path / "result.json").write_text(json.dumps(meta, indent=2) + "\n")


def compare(path):
    results = [json.loads((path / name / "result.json").read_text()) for name in ("ms", "sg")]
    require([v["backend"] for v in results] == ["ms", "sg"] and
            all(v["shape_rows"] == list(ROWS) for v in results), "side identity")
    report = {"passed": False, "pre_cmhc": False, "training_model": False,
              "total": 0, "different": 0, "orientation_negative": 0, "rows": {}}
    for rows in ROWS:
        values = []
        inputs = operands(rows)
        for key, m in zip(("ms", "sg"), results):
            row = m["cases"][str(rows)]
            v = np.load(path / key / f"{rows}.npy", allow_pickle=False)
            require(v.dtype == np.float32 and v.shape == inputs[0].shape and np.isfinite(v).all()
                    and row["out"] == digest(v) and row["repeats"] == 2 and
                    row["operands"] == [digest(a) for a in inputs], "invalid capture")
            values.append(v)
        a, b = values
        diff = a.view("u4") != b.view("u4")
        x, res, h, post = inputs
        # Exact dyadic arithmetic before the final nearest-even BF16 conversion.
        def reference(w):
            fp = (w @ x + h[:, :, None, :] * post[..., None]).view("u4")
            return (fp + 0x7fff + ((fp >> 16) & 1)) & np.uint32(0xffff0000)
        ref = reference(res.swapaxes(-1, -2))
        neg = reference(res)
        require(np.count_nonzero(ref != neg), "orientation insensitive")
        detail = dict(elements=a.size, different=int(diff.sum()), max_abs=float(np.abs(a-b).max()),
                      vs_r_transpose=[int((w.view("u4") != ref).sum()) for w in values],
                      vs_r=[int((w.view("u4") != neg).sum()) for w in values],
                      first=None if not diff.any() else list(map(int, np.argwhere(diff)[0])))
        report["rows"][str(rows)] = detail
        report["total"] += a.size
        report["different"] += detail["different"]
        report["orientation_negative"] += int(min(detail["vs_r"]) > max(detail["vs_r_transpose"]))
    report["passed"] = not report["different"] and report["orientation_negative"] == len(ROWS)
    with (path / "compare.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print("PAIR", report["passed"], report["different"], report["total"])
    require(report["passed"], "post mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("backend", choices=["ms", "sg", "compare"])
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    if args.backend == "compare":
        compare(args.path)
    else:
        run(args.path / args.backend, args.backend)
