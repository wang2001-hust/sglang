"""Read-only shared checkpoint reader. No framework, routing or device dependencies.

The external publication receipt pins weight.sha256. Metadata and the complete
tensor layout are validated here. A full-file rehash is a separate optional
preflight, never repeated by all the ranks during loading.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import struct

import numpy as np

from x4_layout import (
    V, H, F, K, MULT, E, FULL_INDEX, FULL_CONFIG, REDUCED_CONFIG, REDUCED_MANIFEST,
    require, decode, digest, array_hash, read, write,
)

REDUCED_INDEX = "aee8bed4ea6943efd4a3cbd2307b8b6a7d3b903987ae6f9ae70ef343fe531aa8"
DTYPE = {k: np.dtype(v) for k, v in {"BF16": "<u2", "F32": "<f4", "I32": "<i4"}.items()}
SIZES = {
    61: (559, 72615, 2130796840440, 2130805049320),
    8: (82, 10552, 312709058048, 312710238952),
}


def schema(n):
    """Independent layer-by-layer shape and dtype contract for this export."""
    require(n in SIZES, ("unsupported model depth", n))
    expected = {}

    def add(name, shape, kind="BF16"):
        require(name not in expected, ("duplicate specification", name))
        expected[name] = (shape, kind)

    for prefix in ("", "mtp.0."):
        add(prefix + "norm.weight", (H,))
        add(prefix + "hc_head_base", (MULT,), "F32")
        add(prefix + "hc_head_fn", (MULT, MULT*H), "F32")
        add(prefix + "hc_head_scale", (1,), "F32")
    add("embed.weight", (V, H))
    add("head.weight", (V, H))
    add("mtp.0.enorm.weight", (H,))
    add("mtp.0.hnorm.weight", (H,))
    add("mtp.0.eh_proj.weight", (H, 2*H))
    for i in range(n+1):
        prefix = f"layers.{i}." if i < n else "mtp.0."
        for role in ("attn", "ffn"):
            add(prefix + role + "_norm.weight", (H,))
            for field, shape in (("base", (32,)), ("fn", (32, H*MULT)), ("scale", (3,))):
                add(prefix + f"hc_{role}_{field}", shape, "F32")
        for field, shape in (
            ("kv_a_layernorm", (512,)), ("q_norm", (1536,)),
            ("fused_qkv_a_proj", (2112, H)), ("q_b_proj", (24576, 1536)),
            ("kv_b_proj", (32768, 512)), ("wo_b", (H, 16384)),
        ):
            add(prefix + f"attn.{field}.weight", shape)
        add(prefix + "ffn.gate.weight", (E, H), "F32")
        if i < 3:
            add(prefix + "ffn.gate.tid2eid", (V, K), "I32")
        else:
            add(prefix + "ffn.gate.bias", (E,), "F32")
        for j in range(E+1):
            base = prefix + ("ffn.shared_experts." if j == E else f"ffn.experts.{j}.")
            for name in ("w1", "w3", "w2"):
                add(base + name + ".weight", (H, F) if name == "w2" else (F, H))
    require(len(expected) == SIZES[n][1], "schema tensor count")
    return expected


def _identity(path):
    # Read-only bind mounts or symbolic links to verified shards may be used.
    s = path.stat()
    require(stat.S_ISREG(s.st_mode), ("expected checkpoint file", path))
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _inspect_header(file, size, expected, mapping, result):
    with file.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        require(0 < length <= min(64 << 20, size-8), ("invalid header", file))
        raw = f.read(length)
        require(len(raw) == length, ("short header", file))
    header = decode(raw)
    require(header.pop("__metadata__", {}).get("format") == "pt", ("safetensors format", file))
    cursor = 0
    for key, spec in sorted(header.items(), key=lambda p: p[1]["data_offsets"][0]):
        require(key not in result and mapping.get(key) == file.name, ("misplaced or duplicate", key))
        shape = tuple(spec["shape"])
        kind = spec["dtype"]
        require((shape, kind) == expected[key] and all(type(d) is int for d in shape),
                ("shape/dtype", key, shape, kind))
        dtype = DTYPE[kind]
        lo, hi = spec["data_offsets"]
        require(type(lo) is type(hi) is int and lo == cursor and
                hi-lo == math.prod(shape)*dtype.itemsize, ("byte range", key))
        result[key] = (file, 8+length+lo, shape, dtype, kind)
        cursor = hi
    require(0 < cursor <= 4 << 30 and 8 + length + cursor == size, ("payload", file))
    return cursor


def _manifest(blob, shard_count):
    hashes = {}
    for row in blob.decode("ascii").splitlines():
        checksum, name = row.split()
        require(name not in hashes and re.fullmatch("[0-9a-f]{64}", checksum), ("manifest", name))
        hashes[name] = checksum
    files = {f"model-{i:05d}-of-{shard_count:05d}.safetensors" for i in range(1, shard_count+1)}
    require(set(hashes) == files and len(set(hashes.values())) == shard_count, "incomplete manifest")
    return hashes


class FullBank:
    def __init__(self, path, manifest_sha256, reduced=False):
        self.path = root = Path(path).resolve(strict=True)
        require(not any(part.startswith(".building-") for part in root.parts)
                and not any(root.glob("*.partial")), "checkpoint still under construction")
        self.reduced = bool(reduced)
        n = 8 if reduced else 61
        nfiles, nkeys, payload, disk = SIZES[n]
        cfg_pin = REDUCED_CONFIG if reduced else FULL_CONFIG
        idx_pin = REDUCED_INDEX if reduced else FULL_INDEX
        if reduced:
            require(manifest_sha256 in (None, REDUCED_MANIFEST), "reduced manifest pin")
            manifest_sha256 = REDUCED_MANIFEST
        require(isinstance(manifest_sha256, str) and re.fullmatch("[0-9a-f]{64}", manifest_sha256),
                "pin the published weight.sha256 digest")
        self.identities = {}
        self.used, self.keys, self.digests = set(), {}, {}

        def checked(name, pin=None):
            file = root / name
            self.identities[file] = _identity(file)
            blob = file.read_bytes()
            require(pin is None or digest(blob) == pin, ("unexpected SHA256", name))
            return blob

        self.cfg = decode(checked("config.json", cfg_pin))
        require(self.cfg["num_hidden_layers"] == n and self.cfg["num_nextn_predict_layers"] == 1
                and self.cfg["n_routed_experts"] == E and self.cfg["moe_intermediate_size"] == F
                and self.cfg["num_experts_per_tok"] == K and self.cfg["hidden_size"] == H
                and self.cfg["torch_dtype"] == "bfloat16", "model geometry")
        idx = decode(checked("model.safetensors.index.json", idx_pin))
        self.config_sha256, self.index_sha256 = cfg_pin, idx_pin
        self.manifest_sha256 = manifest_sha256
        self.hashes = _manifest(checked("weight.sha256", manifest_sha256), nfiles)
        expected = schema(n)
        mapping = idx["weight_map"]
        require(expected.keys() == mapping.keys() and set(mapping.values()) == self.hashes.keys()
                and idx["metadata"]["total_size"] == payload, "index inventory")
        require({f.name for f in root.glob("*.safetensors")} == self.hashes.keys(), "shard inventory")
        if not reduced or (root/"xing4-progress.json").exists():
            require(decode(checked("xing4-progress.json")) == self.hashes, "incomplete progress")
        if not reduced or (root/"xing4-generation.json").exists():
            gen = decode(checked("xing4-generation.json"))
            require(gen["config"] == self.cfg and gen["seed"] == 123 and gen["version"] == 1 and
                    gen["shard_limit"] == 4 << 30, "generation identity")
        nbytes = total = 0
        for name in sorted(self.hashes):
            file = root / name
            self.identities[file] = ident = _identity(file)
            nbytes += ident[2]
            total += _inspect_header(file, ident[2], expected, mapping, self.keys)
        require(len(self.keys) == nkeys and total == payload and nbytes == disk, "weight totals")
        self.validate_unchanged()
        self.metadata = dict(
            config=cfg_pin, manifest=manifest_sha256, index=idx_pin, layers=n, mtp=1,
            shards=nfiles, tensors=nkeys, payload_bytes=total, shard_bytes=nbytes,
            dtypes=dict(Counter(v[-1] for v in self.keys.values())),
            full_payload_rehashed=False, geometry_verified=True, reduced=self.reduced,
        )

    def validate_unchanged(self):
        for path, ident in self.identities.items():
            require(_identity(path) == ident, ("changed checkpoint file", path))

    def read(self, key, raw=False):
        path, offset, shape, dtype, kind = self.keys[key]
        require(not raw or kind == "BF16", ("expected BF16", key))
        x = np.fromfile(path, dtype=dtype, count=math.prod(shape), offset=offset).reshape(shape)
        value_hash = array_hash(x)
        require(self.digests.setdefault(key, value_hash) == value_hash, ("changed tensor", key))
        self.used.add(key)
        if kind == "BF16" and not raw:
            return np.left_shift(x.astype("<u4"), 16, out=None).view("<f4")
        return x

    def rehash(self):
        for name, pin in sorted(self.hashes.items()):
            with (self.path/name).open("rb") as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == pin, ("shard digest", name))
        self.validate_unchanged()
        self.metadata["full_payload_rehashed"] = True


def owned_keys(bank, info, mtp):
    """All source tensors consumed by one MS worker, including pre-TP dense loads."""
    first, last = info["experts"]
    tail = info["stage"] == info["pp"] - 1
    result = set()
    for key in bank.keys:
        if key.startswith("layers."):
            if int(key.split(".", 2)[1]) not in info["layers"]:
                continue
        elif key.startswith("mtp."):
            if not (tail and mtp):
                continue
        elif key == "embed.weight":
            if not (info["stage"] == 0 or (tail and mtp)):
                continue
        elif not tail:
            continue
        if ".ffn.experts." in key:
            j = int(key.split(".ffn.experts.", 1)[1].split(".", 1)[0])
            if not first <= j < last:
                continue
        result.add(key)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--reduced", action="store_true")
    p.add_argument("--rehash", action="store_true", help="Read every byte, once per dataset")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    bank = FullBank(args.model, args.manifest_sha256, args.reduced)
    if args.rehash:
        bank.rehash()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(bank.path),
                "provide a new receipt path outside the checkpoint")
        write(args.out, bank.metadata)
    print(json.dumps(bank.metadata, sort_keys=True))
