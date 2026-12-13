#!/usr/bin/env python3
"""Offline 2x2 METEOR ego-head interaction, per raw coordinate. No mode selection.

python3 -IB tools/meteor2/forecast_interaction.py --sha256 TRUSTED_DIGEST < trial.json

Input: a single ASCII JSON object, at most 32 KiB. SHA-256 covers the exact
bytes, including whitespace. Obtain it independently from the trial owner.
{"schema":"meteor-ego-factorial-v1","encoding":"f32le-hex",
 "shapes":{"ego":[1,42],"ego_path_6s":[1,3,12,2]},
 "arms":[{"id":"A1","common_sha256":"...","input_sha256":"...",
          "ego":"...","ego_path_6s":"..."}, ...]}

A=(0,0), R=(1,0), G=(0,1), X=(1,1). Supply two fresh runs in order
A1,A2,R1,R2,G1,G2,X1,X2. Declare a common digest covering the fixed
conditions (sample, model, runtime, calibration and held inputs), and
a digest of all model inputs per arm. Inline heads are raw little-endian
float32 bytes encoded with bytes.hex(), not float strings or filenames.
All hex is lowercase. See test_forecast_interaction.py for a full fixture.

I = (X-G) - (R-A). Report all positions in [mode, step, xy] order without
a time-zero point. Keep the three logits and three remaining ego words
separate. Decimal integer strings times 2^-149 give exact values; floating
views are binary64. Zero I means additivity on this trial only. A digest
binds declarations, not the capture, inference, or independence of repeats.
This checks neither accuracy nor physical fidelity.
"""

import argparse
import hashlib
import json
import math
import re
import struct
import sys


LIMIT = 32 * 1024
SHAPES = {"ego": [1, 42], "ego_path_6s": [1, 3, 12, 2]}
ORDER = [role + repeat for role in "ARGX" for repeat in "12"]


def _unique(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("duplicate JSON field")
    return fields


def _hex(value, length):
    if not isinstance(value, str) or len(value) != length or not re.fullmatch("[0-9a-f]+", value):
        raise ValueError(f"expected {length} lowercase hex digits")
    return value


def _words(encoded, shape):
    size = math.prod(shape)
    raw = bytes.fromhex(_hex(encoded, 8 * size))
    values = struct.unpack(f"<{size}f", raw)
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite head")
    # Every finite binary32 is an integer multiple of 2^-149. Scale each
    # operand separately (exact in binary64), then subtract as Python ints.
    return [int(math.ldexp(v, 149)) for v in values]


def _cells(doc):
    if (not isinstance(doc, dict) or doc.keys() != {"schema", "encoding", "shapes", "arms"}
            or doc["schema"] != "meteor-ego-factorial-v1" or doc["encoding"] != "f32le-hex"):
        raise ValueError("invalid manifest schema")
    if doc["shapes"] != SHAPES or any(type(v) is not int for s in doc["shapes"].values() for v in s):
        raise ValueError("expected mode-major shapes [1,42] and [1,3,12,2]")
    arms = doc["arms"]
    if not isinstance(arms, list) or len(arms) != len(ORDER):
        raise ValueError("expected four paired cells")
    seen, cells = {}, {}
    for arm, label in zip(arms, ORDER):
        if (not isinstance(arm, dict) or arm.keys() != {"id", "common_sha256", "input_sha256", *SHAPES}
                or arm["id"] != label):
            raise ValueError(f"expected exact fields and arm {label}")
        if _hex(arm["common_sha256"], 64) != arms[0]["common_sha256"]:
            raise ValueError("mixed conditions")
        key = _hex(arm["input_sha256"], 64)
        role = label[0]
        if key != cells.setdefault(role, key):
            raise ValueError(f"{role} repeat input drift")
        # Compare canonical bytes before numeric decoding, including +/-0.
        heads = {h: arm[h] for h in SHAPES}
        if heads != seen.setdefault(key, heads):
            raise ValueError(f"{label} differs for identical input")
    return {role: {h: _words(seen[key][h], shape) for h, shape in SHAPES.items()}
            for role, key in cells.items()}


def _block(words, shape):
    return {"shape": shape, "nonzero": sum(v != 0 for v in words),
            "signed": [math.ldexp(v, -149) for v in words],
            "units_2m149": [str(v) for v in words]}


def interaction(data, pin):
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != _hex(pin, 64):
        raise ValueError("oversize or SHA-256 mismatch")
    try:
        cells = _cells(json.loads(data.decode("ascii"), object_pairs_hook=_unique))
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc

    def effect(name):
        columns = zip(*(cells[k][name] for k in "ARGX"))
        return [x - g - r + a for a, r, g, x in columns]

    ego = effect("ego")
    return {
        "manifest_sha256": pin, "contrast": "X-G-R+A",
        "ego_path_6s": _block(effect("ego_path_6s"), [3, 12, 2]),
        "ego": {"positions_3s": _block(ego[:36], [3, 6, 2]),
                "logits": _block(ego[36:39], [3]), "tail": _block(ego[39:], [3])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sha256", required=True, help="independently recorded manifest SHA-256")
    args = parser.parse_args()
    try:
        result = interaction(sys.stdin.buffer.read(LIMIT + 1), args.sha256)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
