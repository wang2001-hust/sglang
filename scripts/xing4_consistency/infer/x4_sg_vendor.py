"""Restore CMHC after imports by the spawned SGLang scheduler."""
import os
from pathlib import Path
import subprocess

from check_vendor import selection, require, sha


def activate():
    env = os.environ
    lib = Path(env["ATK_CUSTOM_OPP_PATH"]).resolve(strict=True)
    vendor = Path(env["CMHC_VENDOR_DIR"]).resolve(strict=True)
    require(lib == (vendor/"op_api/lib/libcust_opapi.so").resolve(strict=True) and
            sha(lib) == env["X4_CMHC_PIN"], "invalid SG vendor")
    site = Path("/usr/local/python3.12.15/lib/python3.12/site-packages")
    # Only these extensions are shipped by the pinned container. SG appends
    # its wheels' vendor dependencies at the front when a scheduler imports it.
    known = [site/"deep_ep/vendors/hwcomputing"]
    known.extend(site/"sgl_kernel_npu/_cann/vendors"/d for d in (
        "sgl_kernel_npu", "vendor_sgl_cann_recipes_infer",
        "vendor_sgl_ops_transformer_dsv4_transformer",
        "vendor_sgl_ops_transformer_experimental_transformer",
        "vendor_sgl_ops_transformer_transformer"))
    inspected = {}
    # The dynamically compiled Ascend extensions add Python's lib64 candidate
    # even on this image which installs the interpreter under lib. Never use a
    # missing library path as a vendor and never create the missing directory.
    python_root = site.parents[2]
    toolkit = Path(env["ASCEND_HOME_PATH"]).resolve(strict=True)
    trusted = (python_root, toolkit, Path("/usr/local/Ascend/driver"))
    for key, target, suffix in (("ASCEND_CUSTOM_OPP_PATH",vendor,""),
                                ("LD_LIBRARY_PATH",lib.parent,"op_api/lib")):
        paths = env[key].split(os.pathsep)
        allowed = {(v/suffix).resolve(): v for v in known}
        for i, entry in enumerate(paths):
            require(entry and Path(entry).is_absolute(), ("invalid path", key))
            real = Path(entry).resolve()
            if real == target:
                paths.insert(0, paths.pop(i))
                env[key] = os.pathsep.join(paths)
                break
            if key == "LD_LIBRARY_PATH" and real not in allowed and any(real.is_relative_to(v) for v in trusted):
                require(not (real/lib.name).exists() and (not real.exists() or real.is_dir()),
                        ("unsafe runtime library prefix", key, str(real)))
                print("SG_RUNTIME_DIR",real,real.is_dir(),flush=True)
                continue
            require(real in allowed, ("unexpected SG plugin",key,str(real)))
            plugin = (allowed[real]/"op_api/lib/libcust_opapi.so").resolve(strict=True)
            if str(plugin) not in inspected:
                exported = subprocess.check_output(["nm","-D","--defined-only",str(plugin)],text=True)
                require("aclnnMhcPreCmhc" not in exported, ("conflicting CMHC plugin",str(plugin)))
                inspected[str(plugin)] = sha(plugin)
        else:
            raise ValueError("CMHC disappeared from "+key)
    selection(env)
    print("SG_VENDOR",os.getpid(),str(lib),"plugins",len(inspected),flush=True)
    return inspected
