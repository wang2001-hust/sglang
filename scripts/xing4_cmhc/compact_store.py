"""Create a transparent, verified storage-only variant of one frozen capture.

All kernels, model code, options and checks are identical. Only the serializer
of rank-local arrays changes, after the model has emitted all captured fields.
The original stage and every existing archive are read-only.
"""
import argparse
import difflib
from pathlib import Path
import shutil

from check_vendor import require, sha


PARENT = "7f50695e86ccf7c05d5946305d102281e8fea32a182dcb89f10aa708b54c6725"
SINGLE = "e620fcf0b6ad5a7ee12783a32a16db25d48f93c93d65d316086571a755c40445"
LINE = '        np.savez(str(self.base) + ".npz", **self.data)'
STORAGE = '''        # Lossless NPZ compression, only after all captured values are finalized.
        dst = str(self.base) + ".npz"
        with open(dst, "xb") as stream:
            np.savez_compressed(stream, **self.data)
        with np.load(dst, allow_pickle=False) as restored:
            if set(restored.files) != set(self.data):
                raise ValueError("compressed field set")
            for key, original in self.data.items():
                arr = restored[key]
                if (arr.dtype != original.dtype or arr.shape != original.shape
                        or array_hash(arr) != array_hash(original)):
                    raise ValueError(("compressed round trip", key))
        details["storage"] = dict(format="np.savez_compressed", verified=len(self.data))'''


def convert(stage,dest):
    require(not dest.exists() and sha(stage/"frozen.sha256")==PARENT, "unexpected stage")
    files = {name:h for h,name in (ln.split("  ",1) for ln in
             (stage/"frozen.sha256").read_text().splitlines())}
    require(files["sg_single.py"]==SINGLE and all(Path(n).name==n and
            sha(stage/n)==h for n,h in files.items()),"source integrity")
    raw=(stage/"sg_single.py").read_bytes().decode()
    require(raw.count(LINE)==1, "ambiguous output point")
    updated=raw.replace(LINE,STORAGE)
    compile(updated,"sg_single.py","exec")
    dest.mkdir(mode=0o700)
    for n in files:
        if n!="sg_single.py":
            shutil.copyfile(stage/n, dest/n)
    (dest/"sg_single.py").write_bytes(updated.encode())
    patch = difflib.unified_diff(raw.splitlines(True),updated.splitlines(True),
             fromfile="a/sg_single.py",tofile="b/sg_single.py")
    (dest/"storage.diff").write_bytes("".join(patch).encode())
    entries = sorted((sha(p),p.name) for p in dest.iterdir() if p.is_file())
    (dest/"frozen.sha256").write_bytes("".join(f"{h}  {n}\n" for h,n in entries).encode())
    print("COMPACT",sha(dest/"frozen.sha256"),sha(dest/"sg_single.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",type=Path)
    parser.add_argument("dest",type=Path)
    convert(**vars(parser.parse_args()))
