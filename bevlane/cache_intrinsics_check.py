"""Optional offline consistency check of one converter K. Never reads images or repairs K."""
import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _keys(obj, required, optional=""):
    need = set(required.split())
    _require(type(obj) is dict and need <= obj.keys() <= need | set(optional.split()),
             "missing or unsupported fields")


def _object(items):
    d = dict(items)
    _require(len(d) == len(items), "duplicate JSON key")
    return d


def _finite(s):
    v = float(s)
    _require(math.isfinite(v), "nonfinite value")
    return v


def _read(blob, digest):
    _require(type(blob) is bytes and type(digest) is str and hashlib.sha256(blob).hexdigest() == digest,
             "digest mismatch")
    return json.loads(blob.decode("utf-8"), object_pairs_hook=_object,
                      parse_float=_finite, parse_constant=_finite)


def _size(w, h):
    _require(all(type(v) is int and 0 < v < 2**31 for v in (w, h)), "invalid dimensions")
    return w, h


def _raster(d):
    return _size(d["width"], d["height"])


def _matrix(k, stored=False):
    _require(type(k) is list and len(k) == 3, "K must have three rows")
    for row in k:
        _require(type(row) is list and len(row) == 3, "K must have three columns")
        for x in row:
            _require(type(x) is float or (not stored and type(x) is int and abs(x) < 2**53),
                     "expected binary64 camera matrix")
    _require(k[2] == [0, 0, 1] and k[1][0] == 0 and k[0][0] > 0 and k[1][1] > 0,
             "invalid pinhole matrix")
    return k


def _check(w, m):
    _keys(m, "scene img_hw cams frames", "bev_res bev_size bev_h bev_w bev_xh bev_yh")
    src, cal, sd = w["source"], w["calibration"], w["declared"]
    cache, obs = w["conversion"], w["decoded_cache"]
    _keys(src, "sha256 basis width height plane orientation")
    _keys(cal, "id source_sha256 width height plane orientation mapping model K")
    _keys(sd, "source_sha256 calibration_id width height")
    _keys(cache, "source_sha256 calibration_id image sha256 operation")
    _keys(obs, "sha256 width height orientation")
    for name in (w["scene"], w["camera"], src["plane"], cal["id"], cache["image"]):
        _require(type(name) is str and name and name == name.strip(), "invalid identity")
    for key in (src["sha256"], obs["sha256"]):
        _require(type(key) is str and re.fullmatch("[0-9a-f]{64}", key), "invalid image digest")
    _require(src["sha256"] == sd["source_sha256"] == cal["source_sha256"] == cache["source_sha256"]
             and cal["id"] == sd["calibration_id"] == cache["calibration_id"]
             and obs["sha256"] == cache["sha256"], "wrong image or calibration binding")
    _require(src["basis"] in ("decoded", "trusted-record") and cal["model"] == "pinhole"
             and cal["plane"] == src["plane"] and cal["mapping"] == "identity"
             and cal["orientation"] == src["orientation"] == obs["orientation"] == "upright"
             and cache["operation"] == "full-frame-area-only", "unsupported pixel mapping")
    iw, ih = _raster(src)
    _require((iw, ih) == _raster(cal) == _raster(sd), "source/calibration size mismatch")
    ow, oh = _raster(obs)
    hw = m["img_hw"]
    _require(type(hw) is list and len(hw) == 2 and _size(hw[1], hw[0]) == (ow, oh)
             and ow <= iw and oh <= ih, "cache size mismatch or upsampling")

    _require(m["scene"] == w["scene"] and type(w["frame"]) is int and w["frame"] >= 0
             and type(m["frames"]) is list and type(m["cams"]) is dict, "invalid scene or frame")
    rows = {}
    for row in m["frames"]:
        _keys(row, "frame imgs", "gt")
        n = row["frame"]
        _require(type(n) is int and n >= 0 and n not in rows and type(row["imgs"]) is dict,
                 "invalid or duplicate frame")
        rows[n] = row["imgs"]
    camera = w["camera"]
    _require(re.fullmatch(r"CAM_(FRONT|BACK)_(WIDE|LEFT|RIGHT|NARROW)", camera)
             and rows.get(w["frame"], {}).get(camera) == cache["image"], "cache row mismatch")
    cam = m["cams"].get(camera)
    _keys(cam, "K", "T_ego_cam")

    # extract_gt / add_narrow_cams: float64 K, multiply by the rounded ratio
    # (not multiply first then divide), tolist() and json.dump, before dataset fp32.
    source, stored = _matrix(cal["K"]), _matrix(cam["K"], stored=True)
    for r, scale in enumerate((ow / iw, oh / ih, 1.0)):
        for old, new in zip(source[r], stored[r]):
            _require((float(old) * scale).hex() == new.hex(), "stored K differs from converter")


def check(witness, manifest, witness_sha256):
    """Check one externally pinned witness and raw converter manifest, both bytes.

    Returns None on consistency only; raises ValueError on unsupported or bad input.
    Witness authenticity, pixels, T, other rows and model provenance are not checked.
    """
    try:
        w = _read(witness, witness_sha256)
        _keys(w, "schema manifest_sha256 scene frame camera source calibration declared conversion decoded_cache")
        _require(w["schema"] == "meteor-cache-K-v1", "unsupported witness schema")
        _check(w, _read(manifest, w["manifest_sha256"]))
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid metadata encoding") from exc


WITNESS_LIMIT = 64 * 1024
MANIFEST_LIMIT = 32 * 1024 * 1024


def _capped(stream, limit, name):
    data = stream.read(limit + 1)
    _require(type(data) is bytes and 0 < len(data) <= limit, f"empty or oversized {name}")
    return data


def _witness(path):
    _require(all(hasattr(os, flag) for flag in ("O_NONBLOCK", "O_NOFOLLOW", "O_NOCTTY")),
             "CLI requires POSIX file flags")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY)
    try:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode), "witness must be a regular file")
        _require(0 < info.st_size <= WITNESS_LIMIT, "empty or oversized witness")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = _capped(f, WITNESS_LIMIT, "witness")
        _require(len(data) == info.st_size, "witness size changed")
        return data
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--witness-sha256", required=True, help="independently supplied SHA256")
    parser.add_argument("witness", help="pinned witness JSON; pass raw converter manifest on stdin")
    args = parser.parse_args()
    try:
        witness = _witness(args.witness)
        manifest = _capped(sys.stdin.buffer, MANIFEST_LIMIT, "manifest")
        check(witness, manifest, args.witness_sha256)
    except (ValueError, OSError) as exc:
        print("HOLD:", exc, file=sys.stderr)
        return 1
    print("CONSISTENT: one declared camera frame only; evidence not authenticated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
