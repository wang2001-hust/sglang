"""Independent native-PreCmhc operator checks. A model run remains mandatory."""
import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import numpy as np
from check_vendor import save, sha, mapped_vendor, require
from post_probe import digest
from pre_contract import ROLES, EPS, SIZES, layouts, identity, validate

BLENDS = (97,100)


def operands(n, blend):
    require(blend in BLENDS and n in SIZES, "probe input")
    rng = np.random.Generator(np.random.PCG64(123 + n))
    def rand(shape, denominator):
        return rng.integers(-128, 128, shape, dtype=np.int16).astype(np.float32) / np.float32(denominator)
    x, phi = rand((n,1,4,7168),128), rand((32,28672),16384)
    # The two cases differ only in the actual permutation basis fed into ACLNN.
    alpha = np.asarray([0.09375, 0.15625, 0.125], dtype=np.float32)
    bias = rand((32,), 512)
    perm = np.eye(4, dtype="f4")[list(permutations(range(4)))]
    g = blend / 100
    return x, phi, alpha, bias, (perm*g + (1.0-g)/4).astype("f4")


def meta():
    folder = Path(os.environ["X4_CMHC_BRIDGE"]).resolve(strict=True)
    info = json.loads((folder/"bridge.json").read_bytes())
    require(info["bridge"] == sha(folder/"x4_bridge.so") and
            info["source"] == sha(Path(__file__).with_name("op_bridge.cc")), "wrong bridge")
    return identity(info)


def backend(side):
    require(os.environ["ASCEND_RT_VISIBLE_DEVICES"] in set("01234567"), "one card only")
    if side == "ms":
        import mindspore as ms
        from check_vendor import activate_ms_vendor
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
        from mindspore.device_context.ascend.op_tuning import aclnn_cache
        aclnn_cache(enable_global_cache=False, cache_queue_length=0)
        from hyper_parallel.custom_ops.experimental import npu_mhc_pre_cmhc
        activate_ms_vendor(ms)

        def call(data):
            args = [ms.Tensor(a, ms.bfloat16 if i==0 else ms.float32) for i,a in enumerate(data)]
            # Match FusedCMHCHyperConnectionModule.construct exactly. The Python
            # binding accepts perm_mats as argument five and defaults gamma to None.
            out = npu_mhc_pre_cmhc(*args, hc_eps=EPS, norm_eps=EPS)
            return extract(out, ms, lambda a:a.astype(ms.float32).asnumpy().copy())
        return call, dict(framework="mindspore", version=ms.__version__,
                          binding=npu_mhc_pre_cmhc.__module__, name="npu_mhc_pre_cmhc"), None
    import torch
    import torch_npu
    from torch_bridge import Bridge
    torch.npu.set_device(0)
    impl = Bridge(os.environ["X4_CMHC_BRIDGE"], pin=os.environ["X4_CMHC_PIN"], operator_probe=True)

    @torch.no_grad()
    def call(data):
        args = [torch.from_numpy(a).to(device="npu:0", dtype=torch.bfloat16 if i==0
                else torch.float32) for i,a in enumerate(data)]
        out = impl.pre(*args[:4], perm_mats=args[4], hc_eps=EPS, norm_eps=EPS)
        return extract(out, torch, lambda a:a.detach().float().cpu().numpy().copy())
    return call, dict(framework="torch", version=torch.__version__, torch_npu=torch_npu.__version__,
                      binding="torch_bridge.Bridge.pre", name="aclnnMhcPreCmhc"), impl


def extract(out, mod, to_host):
    require(len(out)==7, "unexpected return count")
    expected = layouts(int(out[0].shape[0]))
    measured, result = [], []
    for role, val, spec in zip(ROLES, out, expected, strict=True):
        row = dict(name=role, dtype={mod.bfloat16:"bf16", mod.float32:"fp32"}.get(val.dtype),
                   shape=list(val.shape))
        require(row == spec, ("inspect installed vendor ABI", role, row, spec))
        arr = to_host(val)
        require(arr.dtype == np.float32 and np.isfinite(arr).all(), ("non-finite", role))
        if role=="hin":
            require(not (arr.view("u4") & 65535).any(), "BF16 input aggregation")
        measured.append(row)
        result.append(arr)
    return measured, result


def evaluate(root, side):
    dest = root/side
    dest.mkdir(mode=0o700)
    stamp = meta()
    call, backend_info, bridge = backend(side)
    shapes, records = {}, {}
    count = 0
    for n in SIZES:
        for blend in BLENDS:
            key = f"{n}-{blend}"
            data = operands(n,blend)
            fingerprints = [digest(d) for d in data]
            for repeat in range(2):
                spec, values = call(data)
                count += 1
                require(spec == layouts(n), "outer dims")
                shapes[str(n)] = spec
                require([digest(d) for d in data]==fingerprints,"mutated inputs")
                digests = {r:digest(a) for r,a in zip(ROLES,values,strict=True)}
                if repeat == 0:
                    records[key]=dict(inputs=fingerprints,outputs=digests)
                    with (dest/(key+".npz")).open("xb") as stream:
                        np.savez(stream, **dict(zip(ROLES,values,strict=True)))
                else:
                    require(records[key]["outputs"] == digests, ("unstable kernel", side, key))
            print("NATIVE",side,n,blend,flush=True)
        require(records[f"{n}-97"]["outputs"]["hres"] != records[f"{n}-100"]["outputs"]["hres"],
                ("permutation basis not observed", n))
    # The MS worker never explicitly dlopens the custom library for this test.
    # A mapped handle must be present after the native operation executes.
    runtime = mapped_vendor()
    require(meta() == stamp, "bridge or vendor library changed")
    require(count==len(SIZES)*4 and (not bridge or bridge.calls==dict(cmhc=count,post=0)), "op count")
    common=dict(identity=stamp, layouts=shapes, measured=True, model_verified=False, vendor_mapped=True)
    save(dest/"events.json",dict(**common, side=side, backend_version=backend_info["version"],
                                backend=backend_info, runtime=runtime, records=records,
                                calls=count, same_side=True, script=sha(Path(__file__))))
    if side=="ms":
        # Only signatures, empirical shapes, dtypes and counts. No numeric output.
        proof=dict(**common,stage="ms",ms_calls=count,same_side_ms=True)
        validate(proof,stamp,paired=False)
        save(root/"layouts.json",proof)


def compare(root):
    stamp = meta()
    m, g = [json.loads((root/side/"events.json").read_bytes()) for side in ("ms","sg")]
    require([m["side"],g["side"]]==["ms","sg"], "sides")
    source = json.loads((root/"layouts.json").read_bytes())
    validate(source,stamp,paired=False)
    changes = {}
    items, total = 0,0
    keys = {f"{n}-{blend}" for n in SIZES for blend in BLENDS}
    for r in (m,g):
        require(r["identity"]==stamp and r["script"]==sha(Path(__file__)) and
                r["same_side"] and r["vendor_mapped"] and r["measured"] and
                not r["model_verified"] and set(r["records"])==keys and
                r["layouts"]==source["layouts"] and r["calls"]==source["ms_calls"], "events")
    for key in sorted(keys):
        lhs, rhs = m["records"][key], g["records"][key]
        n, blend = map(int,key.split("-"))
        require(lhs["inputs"] == rhs["inputs"] == [digest(a) for a in operands(n,blend)],"operand hashes")
        with np.load(root/"ms"/(key+".npz"),allow_pickle=False) as x, \
             np.load(root/"sg"/(key+".npz"),allow_pickle=False) as y:
            require(list(x.files)==list(y.files)==list(ROLES), "tensor set")
            for row in layouts(n):
                name=row["name"]
                a,b=x[name],y[name]
                require(a.dtype==b.dtype==np.float32 and a.shape==b.shape==tuple(row["shape"])
                        and np.isfinite(a).all() and np.isfinite(b).all() and
                        digest(a)==lhs["outputs"][name] and digest(b)==rhs["outputs"][name], "outputs")
                items += 1
                total += a.size
                different=a.view("u4")!=b.view("u4")
                if different.any():
                    changes[key+"/"+name]=dict(first=np.argwhere(different)[0].tolist(),
                        count=int(different.sum()), max_abs=float(np.abs(a.astype("f8")-b).max()))
    save(root/"differences.json",dict(outputs=items,total=total,changes=changes,passed=not changes))
    proof=dict(source,stage="paired",paired_outputs=items,sg_calls=g["calls"],same_side_sg=True,
               passed=not changes,mismatched_outputs=len(changes))
    validate(proof, stamp, paired=True)
    save(root/"paired.json", proof)
    print("PAIRED", items, total, "model run still required", flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("ms","sg","compare"))
    p.add_argument("root",type=Path)
    opt=p.parse_args()
    if opt.mode=="compare":
        compare(opt.root)
    else:
        evaluate(opt.root,opt.mode)
