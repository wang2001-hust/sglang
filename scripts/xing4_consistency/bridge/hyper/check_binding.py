"""Import the installed, pinned r1.0.0 binding on an Ascend worker. No model/kernel call."""
import argparse
from hashlib import file_digest
import importlib.metadata as package
import inspect
import json
import os
from pathlib import Path
import re

OFFICIAL_EXTENSION = "ff92d773f60ece998eccbd161430433c1e2a94254c979419ae3f263f88aea87a"
OFFICIAL_IMPLEMENTATION = "6e21dfb9b3a08850061aa9a089eb49239236bcf8cec8c0abc7e49a0bcfe6799a"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with open(path,"rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(pin):
    require(re.fullmatch(r"[a-f0-9]{64}",pin), "invalid extension digest")
    require(os.environ.get("HYPER_PARALLEL_PLATFORM")=="mindspore", "expected MindSpore platform")
    home=Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    require(home == Path("/usr/local/Ascend/cann-9.2.2").resolve(strict=True)
            and home.name == "cann-9.2.2", "unexpected toolkit")
    pkg=package.distribution("hyper_parallel")
    require(pkg.version=="1.0.1" and package.version("mindspore")=="2.11.0", "wrong wheels")
    base=Path(pkg.locate_file("hyper_parallel/platform/mindspore/custom_ops")).resolve(strict=True)
    impl=(base/"custom_op_impl.py").resolve(strict=True)
    binary=(base/"build/lib/hyper_parallel_custom_ops_ms.so").resolve(strict=True)
    require(sha(binary)==pin and sha(impl)==OFFICIAL_IMPLEMENTATION,
            "matched r1.0.0/a76ae0f8 binding required")
    import mindspore as ms
    from hyper_parallel.custom_ops.experimental import npu_mhc_pre_cmhc, npu_mhc_post
    from hyper_parallel.platform.mindspore.custom_ops import custom_op_impl
    ext=custom_op_impl._custom_ops
    loaded = Path(ext.__file__).resolve(strict=True)
    require(Path(custom_op_impl.__file__).resolve(strict=True)==impl and loaded==binary
            and sha(loaded)==pin and ms.__version__=="2.11.0", "unverified module replacement")
    symbols=("npu_mhc_pre_cmhc","npu_mhc_pre_cmhc_backward","npu_mhc_post","npu_situ_glu")
    require(all(callable(getattr(ext,key,None)) for key in symbols), "missing HyperParallel binding")
    require(callable(npu_mhc_post) and callable(npu_mhc_pre_cmhc), "missing public functions")
    signature=inspect.signature(npu_mhc_pre_cmhc)
    require(list(signature.parameters)==["x","phi","alpha","bias","perm_mats","gamma","hc_eps","norm_eps"]
            and signature.parameters["gamma"].default is None, str(signature))
    mapped = {Path(row.split(None,5)[5].strip()).resolve(strict=True)
              for row in Path("/proc/self/maps").read_text().splitlines()
              if "hyper_parallel_custom_ops_ms.so" in row}
    require(mapped == {binary}, "ambiguous or missing mapped extension")
    return dict(mindspore=ms.__version__,hyper_parallel=pkg.version,plugin=str(binary),
                implementation=sha(impl), extension_sha256=pin, binary_from_official_wheel=pin==OFFICIAL_EXTENSION,
                symbols=symbols, public_signature=str(signature), imported=True, kernel_executed=False,
                model_verified=False, pid=os.getpid(), cann=str(home))


if __name__=="__main__":
    argp=argparse.ArgumentParser()
    argp.add_argument("--extension-sha256",default=OFFICIAL_EXTENSION,
                      help="Use a recorded build digest for an independently rebuilt extension.")
    args=argp.parse_args()
    print(json.dumps(check(args.extension_sha256),sort_keys=True))
