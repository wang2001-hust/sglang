"""Require both CMHC entry points and their workspace functions in the selected DSO."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PREFIXES = ("aclnnMhcPreCmhc", "aclnnMhcPreCmhcBackward")
SYMBOLS = tuple(prefix + suffix for prefix in PREFIXES for suffix in ("", "GetWorkspaceSize"))


class DlInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("base", C.c_void_p),
                ("name", C.c_char_p), ("address", C.c_void_p)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def owner(func):
    get = C.CDLL(None).dladdr
    get.argtypes, get.restype = [C.c_void_p, C.POINTER(DlInfo)], C.c_int
    info = DlInfo()
    require(get(C.cast(func, C.c_void_p), C.byref(info)) == 1 and info.path,
            "no owning shared object")
    return Path(os.fsdecode(info.path)).resolve(strict=True)


def symbols(raw):
    names = {}
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[-2] in {"T", "W"}:
            n = fields[-1].split("@", 1)[0]
            if n in SYMBOLS:
                names[n] = fields[-2]
    require(set(names) == set(SYMBOLS), "missing exported CMHC functions: " +
            ", ".join(sorted(set(SYMBOLS) - set(names))))
    return names


def selection(env):
    vendor = Path(env["CMHC_VENDOR_DIR"]).resolve(strict=True)
    require(vendor.is_dir() and vendor.name == "customize_transformer", "wrong CMHC vendor")
    libdir = (vendor / "op_api/lib").resolve(strict=True)
    library = (libdir / "libcust_opapi.so").resolve(strict=True)
    require(library.is_file() and library.is_relative_to(vendor), "unexpected library location")
    for key, target in [("ATK_CUSTOM_OPP_PATH", library),
                        ("ASCEND_CUSTOM_OPP_PATH", vendor), ("LD_LIBRARY_PATH", libdir)]:
        value = env[key] if key == "ATK_CUSTOM_OPP_PATH" else env[key].split(os.pathsep, 1)[0]
        require(value and Path(value).resolve(strict=True) == target, "wrong precedence for " + key)
    return vendor, library


def activate_ms_vendor(ms):
    """MindSpore prepends its own plugin on import. Reassert the pinned vendor before any kernel."""
    library = Path(os.environ["ATK_CUSTOM_OPP_PATH"]).resolve(strict=True)
    require(sha(library) == os.environ["X4_CMHC_PIN"], "wrong pinned vendor")
    plugin = (Path(ms.__file__).resolve().parent/"lib/plugin/ascend").resolve(strict=True)
    paths = os.environ["LD_LIBRARY_PATH"].split(os.pathsep)
    if Path(paths[0]).resolve(strict=True)==plugin:
        require(len(paths)>1 and Path(paths[1]).resolve(strict=True)==library.parent,
                "unexpected path before MindSpore launch")
        require(not (plugin/library.name).exists(), "conflicting MindSpore vendor")
        paths[0],paths[1] = paths[1],paths[0]
        os.environ["LD_LIBRARY_PATH"]=os.pathsep.join(paths)
    selection(os.environ)
    print("MS pre-launch CMHC path",paths[0],"plugin",plugin,flush=True)


def mapped_vendor():
    """Check what this worker actually loaded, without dlopen of another vendor."""
    _, library = selection(os.environ)
    lines = Path("/proc/self/maps").read_text().splitlines()
    matches = {Path(row.split(None,5)[5].strip()).resolve(strict=True)
               for row in lines if "libcust_opapi.so" in row}
    require(library in matches, "expected CMHC library not mapped in this process")
    require(sha(library) == os.environ["X4_CMHC_PIN"], "mapped vendor changed on disk")
    for p in matches - {library}:
        raw = subprocess.check_output(["nm","-D","--defined-only",str(p)], text=True)
        require("aclnnMhcPreCmhc" not in raw, ("ambiguous vendor library", str(p)))
    return dict(pid=os.getpid(), chosen=str(library), vendor_maps=sorted(map(str,matches)),
                device=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                cxx_runtime=sorted({s.split(None,5)[5].strip() for s in lines if "libstdc++.so" in s}))


def inspect_vendor(env, pin=None):
    vendor, library = selection(env)
    digest = sha(library)
    if pin is not None:
        require(pin == digest, "library digest does not match build record")
    exports = symbols(subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True))
    lib = C.CDLL(str(library), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    for name in SYMBOLS:
        require(owner(getattr(lib, name)) == library, "resolved another library for " + name)
    require(sha(library) == digest, "library changed while loading")
    headers = {f.name: sha(f) for f in sorted((vendor / "op_api/include").rglob("*.h"))
               if "cmhc" in f.name.lower()}
    return lib, {"vendor": str(vendor), "file": str(library), "sha256": digest,
                 "symbols": exports, "header_digests": headers,
                 "checked": "exports+dladdr", "kernel_executed": False,
                 "model_verified": False, "physical_tp4_pp8_ep64": False}


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(record, out, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    try:
        handle, record = inspect_vendor(os.environ, args.pin)
        if args.out:
            save(args.out, record)
        print("CMHC library resolved", record["sha256"], len(record["symbols"]), "symbols")
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as ex:
        print("CMHC preflight failed", type(ex).__name__, str(ex), file=sys.stderr)
        raise SystemExit(2) from None
