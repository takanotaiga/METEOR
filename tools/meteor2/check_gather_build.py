"""Check externally pinned Gather build claims offline. Never loads or authorizes engines."""
import argparse
import hashlib
import json
import os
import re
import stat
import sys

INPUTS = {
    "imgs": ["uint8", 1, 8, 3, 648, 1152],
    "K": ["float32", 1, 8, 3, 3], "T_cam_ego": ["float32", 1, 8, 4, 4],
    "v0": ["float32", 1], "acc": ["float32", 1, 1],
    "ego_hist": ["float32", 1, 32], "route": ["float32", 1, 13],
}
OUTPUTS = {"ego": ["float32", 1, 42], "ego_path_6s": ["float32", 1, 3, 12, 2]}
EXPORT = {"checkpoint_sha256", "exporter_sha256", "export_flags_sha256",
          "preprocessing_sha256", "io_manifest_sha256"}
BUILD = {"builder_sha256", "build_flags_sha256", "toolchain_sha256", "accelerator_sha256"}


class Mismatch(ValueError):
    pass


def require(condition, label):
    if not condition:
        raise Mismatch(label)


def digest(s):
    require(type(s) is str and re.fullmatch("[0-9a-f]{64}", s) and s != "0" * 64, "invalid SHA256")
    return s


def canonical(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate JSON key")
    return d


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == names, "wrong fields")


def snapshot(path):
    s = os.fstat(path) if type(path) is int else os.lstat(path)
    require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_size > 0, "not a single regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def read_checked(path, expected, size=None):
    # An absent size denotes the small, independently pinned witness, never a binary.
    initial = snapshot(path)
    require(initial[2] <= 8192 if size is None else initial[2] == size, "file size")
    h = hashlib.sha256()
    raw = bytearray()
    with open(path, "rb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as file:
        require(snapshot(file.fileno()) == initial, "file replaced")
        left = initial[2]
        while left:
            block = file.read(min(left, 1024 * 1024))
            require(block, "short read")
            h.update(block)
            if size is None:
                raw.extend(block)
            left -= len(block)
        require(not file.read(1) and snapshot(file.fileno()) == initial == snapshot(path), "file changed")
    require(h.hexdigest() == expected, "file SHA256 mismatch")
    return raw, initial


def verify(witness, onnx, engine, *, witness_sha256, profile_sha256, build_sha256):
    for name, suffix in ((witness, ".json"), (onnx, ".onnx"), (engine, ".engine")):
        require(type(name) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                and name.endswith(suffix), "use a local basename of the correct type")
    digest(profile_sha256)
    digest(build_sha256)
    raw, state = read_checked(witness, digest(witness_sha256))
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    fields(doc, {"schema", "profile", "build"})
    require(doc["schema"] == "meteor2-gather-mixed/v1", "wrong schema")
    p, b = doc["profile"], doc["build"]
    fields(p, EXPORT | {"inputs", "required_outputs", "onnx"})
    fields(b, BUILD | {"profile_sha256", "precision", "tensorrt", "engine"})
    for obj, keys in ((p, EXPORT), (b, BUILD)):
        for k in keys:
            digest(obj[k])
    # Canonical JSON comparison also rejects bools and floats masquerading as dimensions.
    require(canonical(p["inputs"]) == canonical(INPUTS) and
            canonical(p["required_outputs"]) == canonical(OUTPUTS), "Gather I/O mismatch")
    require(b["precision"] == "mixed" and type(b["tensorrt"]) is str and
            re.fullmatch(r"[1-9][0-9]*(?:\.(?:0|[1-9][0-9]*)){2,3}", b["tensorrt"]), "build profile")
    require(hashlib.sha256(canonical(p)).hexdigest() == profile_sha256 == b["profile_sha256"],
            "profile mismatch")
    require(hashlib.sha256(canonical(b)).hexdigest() == build_sha256, "build mismatch")
    for record in (p["onnx"], b["engine"]):
        fields(record, {"sha256", "bytes"})
        digest(record["sha256"])
        require(type(record["bytes"]) is int and record["bytes"] > 0, "bad byte count")
    require(p["onnx"]["sha256"] != b["engine"]["sha256"], "identical artifacts")
    files = {witness: state}
    for name, record in ((onnx, p["onnx"]), (engine, b["engine"])):
        _, files[name] = read_checked(name, record["sha256"], record["bytes"])
    require(all(snapshot(name) == state for name, state in files.items()), "snapshot changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for item in ("witness", "onnx", "engine"):
        parser.add_argument(item, help="bare filename in an immutable local snapshot")
    for key in ("witness", "profile", "build"):
        parser.add_argument("--" + key + "-sha256", required=True, action="append", metavar="PIN")
    args = vars(parser.parse_args())
    for key, value in args.items():
        if key.endswith("_sha256"):
            if len(value) != 1:
                parser.error("supply each pin exactly once")
            args[key] = value[0]
    try:
        verify(**args)
    except (OSError, ValueError, RecursionError) as error:
        print("HOLD:", error if isinstance(error, Mismatch) else type(error).__name__, file=sys.stderr)
        return 2
    print("CLAIMS_MATCH_ONLY: not authorization, authentication or behavioral evidence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
