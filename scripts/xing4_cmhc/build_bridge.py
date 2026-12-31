"""Compile a synchronous ACLNN bridge and verify it before any device calls."""
import argparse
import ctypes as C
import os
from pathlib import Path
import re
import subprocess
from check_vendor import inspect_vendor, owner, require, save, sha
from pre_contract import toolkit

FWD = "aclnnMhcPreCmhc"
BACK = FWD + "Backward"
T = "const aclTensor*"
END = [("uint64_t*", "workspaceSize"), ("aclOpExecutor**", "executor")]
LAUNCH = [("void*", "workspace"), ("uint64_t", "workspaceSize"),
          ("aclOpExecutor*", "executor"), ("aclrtStream", "stream")]
QUERY = {
    FWD: [(T, k) for k in ("x","phi","alpha","bias","gammaOptional","permMats")]
         + [("double","normEps"), ("double","hcEps")]
         + [("aclTensor*", k) for k in ("hIn","hPost","hRes","invRmsOptional",
                                         "hMixOptional","hPreOptional","coeffOptional")] + END,
    BACK: [(T,k) for k in ("x","phi","alpha","gradHIn","gradHPost","gradHRes","invRms",
                            "hMix","hPre","hPost","gamma","perms","coeff")]
          + [("float","hcEps")]
          + [(T,k) for k in ("gradX","gradPhi","gradAlpha","gradBias","gradGamma")] + END,
}

# Full file hashes from the authorized f0f2b325 archive. They bind a source-only
# include fallback when the package does not publish all three original files.
PINNED = {
    "aclnn_mhc_pre_cmhc.h": "a82853e6f92cbb69f046b55c5e78906f76a2018960c65c728b5f9fb9ee435718",
    "aclnn_mhc_pre_cmhc_backward.h": "34fa0c9bcb37222c1bb30172d017ee7a20f09bc528debb92fed89d6b460320cc",
    "aclnn_util.h": "bf850f4c49c72f232d428ce3516197ece7a0316c246110efacf97dd227f24c58",
}


def signature(text, symbol, expected):
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    found = re.findall(r"\baclnnStatus\s+" + re.escape(symbol) + r"\s*\(([^()]*)\)", text)
    require(len(found) == 1, "missing or duplicate declaration: " + symbol)
    args = found[0].split(",")
    require(len(args) == len(expected), "unexpected arity: " + symbol)
    names = []
    for i,(arg,(kind,name)) in enumerate(zip(args, expected, strict=True)):
        tokens = re.findall(r"\w+|\S", arg)
        require(tokens and tokens[:-1] == re.findall(r"\w+|\S", kind)
                and tokens[-1].lower() == name.lower(), (symbol, i, arg, kind, name))
        names.append(tokens[-1].lower())
    return names


def check_signature(text, prefix=FWD):
    return signature(text, prefix+"GetWorkspaceSize", QUERY[prefix])


def resolve_headers(vendor, source):
    inc = Path(vendor) / "op_api/include"
    result = {}
    for name, pin in PINNED.items():
        matches = sorted(inc.rglob(name))
        if matches:
            require(len({sha(p) for p in matches}) == 1, ("multiple incompatible headers", matches))
            chosen = matches[0]
        else:
            require(source is not None, f"missing {name}, set X4_OPS_ROOT to the f0f2b325 ops-transformer directory")
            if name == "aclnn_util.h":
                chosen = source / "common/include/external" / name
            else:
                chosen = source / "mhc" / name[6:-2] / "op_host/op_api" / name
            require(sha(chosen) == pin, ("unexpected fallback header", chosen))
        result[name] = chosen.resolve(strict=True)
    return result


def test_dispatch(bridge):
    """Host-only ABI test via a callback. No NPU kernel is claimed or launched."""
    P, U, D = C.c_void_p, C.c_uint64, C.c_double
    seen = []

    @C.CFUNCTYPE(C.c_int, *([P]*6+[D,D]+[P]*7+[C.POINTER(U),C.POINTER(P)]))
    def record(*args):
        seen.append(list(args[:-2]))
        args[-2][0] = 4096
        args[-1][0] = 999
        return 0

    f = bridge.x4_cmhc_prepare
    f.argtypes = [P,C.POINTER(P),D,D,C.POINTER(U),C.POINTER(P)]
    f.restype = C.c_int
    data = list(range(101,113))
    size, exe = U(), P()
    # Use distinct epsilons. A swap cannot be observed with two 1e-6 values.
    rc = f(C.cast(record,P), (P*12)(*data), 0.125, 0.25, C.byref(size), C.byref(exe))
    require(rc == 0 and size.value == 4096 and exe.value == 999
            and seen == [[*data[:4],None,data[4],0.25,0.125,*data[5:]]],
            ("unexpected workspace argument order", seen, rc, size.value, exe.value))
    return True


def build(folder, post_only, pin, source=None):
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    src = Path(__file__).resolve().with_name("op_bridge.cc")
    args = ["g++", "-O2", "-fPIC", "-shared", "-std=c++17", "-Wall", "-Wextra",
            "-Werror=return-type", "-Wl,-z,defs"]
    report = dict(post_only=post_only, source=sha(src), cann=str(home),
                  post_header=sha(home / "include/aclnnop/aclnn_mhc_post.h"),
                  compiler=subprocess.check_output(["g++","--version"], text=True).splitlines()[0],
                  compiler_path=subprocess.check_output(["g++","-print-file-name=libstdc++.so"], text=True).strip())
    if not post_only:
        report["profile"] = toolkit(home)
        require(pin and re.fullmatch("[a-f0-9]{64}", pin), "expected vendor digest")
        _, vendor = inspect_vendor(os.environ, pin)
        hdrs = resolve_headers(vendor["vendor"], source)
        report.update(vendor=vendor, headers={name: {"path":str(p),"sha256":sha(p)}
                                              for name,p in hdrs.items()})
        for key, prefix, file in [("query", FWD, "aclnn_mhc_pre_cmhc.h"),
                                  ("backward_query", BACK, "aclnn_mhc_pre_cmhc_backward.h")]:
            text = hdrs[file].read_text(encoding="utf-8")
            report[key] = check_signature(text, prefix)
            signature(text, prefix, LAUNCH)
        args.append("-DX4_ENABLE_CMHCPRE")
        args.extend("-I"+str(d) for d in dict.fromkeys(p.parent for p in hdrs.values()))
    folder.mkdir(mode=0o700)
    library = folder / "x4_bridge.so"
    args += ["-I"+str(home/"include"), str(src), "-L"+str(home/"lib64"),
             "-lnnopbase", "-o", str(library)]
    env = dict(os.environ, TMPDIR=str(folder.resolve()))
    subprocess.run(args, env=env, check=True)
    report["command"] = args
    report["bridge"] = sha(library)
    report["kernel_executed"] = False
    lib = C.CDLL(str(library.resolve()), mode=os.RTLD_LOCAL | os.RTLD_NOW)
    if not post_only:
        report["host_dispatch_checked"] = test_dispatch(lib)
        require(owner(lib.aclCreateTensor) == (home / "lib64/libnnopbase.so").resolve(strict=True),
                "aclCreateTensor resolved to another toolkit")
    report["cxx_runtime"] = sorted({row.split(None,5)[5].strip() for row in
                                    Path("/proc/self/maps").read_text().splitlines()
                                    if "libstdc++.so" in row})
    save(folder / "bridge.json", report)
    print("BUILT", "post-only" if post_only else "cmhc", report["bridge"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--post-only", action="store_true")
    p.add_argument("--pin")
    p.add_argument("--source", type=Path, default=os.getenv("X4_OPS_ROOT"))
    opt = p.parse_args()
    build(opt.folder, opt.post_only, opt.pin, opt.source)
