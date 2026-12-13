#!/usr/bin/env python3
"""Compare one explicitly paired, strict METEOR receipt from each ROS log."""

import argparse
import json
import math
from pathlib import Path
import re


MARKER = "gather_receipt {"
_HEX64 = re.compile(r"[0-9a-f]{1,16}")
_FRAME_HEX = re.compile(r"(?:[0-9a-f]{2})+")
SLOTS = (
    "CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE",
    "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_FRONT_NARROW", "CAM_BACK_NARROW",
)


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate receipt field {key!r}")
        fields[key] = value
    return fields


def load_receipt(path, stamp):
    if type(stamp) is not int or stamp <= 0:
        raise ValueError("expected stamp must be a positive integer")
    selected = None
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    with Path(path).open(encoding="utf-8") as log:
        for line in log:
            if MARKER not in line:
                continue
            payload = line.split(MARKER, 1)[1]
            # A colored ROS log can end in an ANSI reset. Decode the entire
            # record so merged log lines cannot hide a second observation.
            record = decoder.decode("{" + payload.rstrip(" \t\r\n").removesuffix("\x1b[0m"))
            recorded_stamp = record.get("stamp_ns")
            if type(recorded_stamp) is not int or recorded_stamp <= 0:
                raise ValueError("invalid logged stamp")
            if recorded_stamp != stamp:
                continue
            if selected is not None:
                raise ValueError(f"duplicate receipt at stamp {stamp}")
            selected = record
    if selected is None:
        raise ValueError(f"missing receipt at stamp {stamp}")
    if type(selected.get("schema")) is not int or selected["schema"] != 1:
        raise ValueError("unsupported receipt schema")
    if selected.get("width") != 1152 or selected.get("height") != 648:
        raise ValueError("invalid Gather model raster")
    values = selected.get("image_fnv1a64")
    if not isinstance(values, list) or len(values) != 8 or not all(
        isinstance(item, str) and _HEX64.fullmatch(item) for item in values
    ):
        raise ValueError("invalid per-slot image fingerprints")
    frame_ids = selected.get("frame_id_hex")
    if not isinstance(frame_ids, list) or len(frame_ids) != 8 or not all(
        isinstance(item, str) and _FRAME_HEX.fullmatch(item) for item in frame_ids
    ) or len(set(frame_ids)) != 8:
        raise ValueError("invalid or repeated camera frame identity")
    for field, length in (("K", 72), ("T_cam_ego", 128)):
        values = selected.get(field)
        if not isinstance(values, list) or len(values) != length or not all(
            type(item) in (float, int) and math.isfinite(item) for item in values
        ):
            raise ValueError(f"invalid {field} array")
    return selected


def compare(left, right):
    rows = []
    if left["frame_id_hex"] != right["frame_id_hex"]:
        raise ValueError("camera frame mapping differs; verify aliases at the recording source")
    for slot, name in enumerate(SLOTS):
        frame = bytes.fromhex(left["frame_id_hex"][slot]).decode("utf-8")
        row = {"slot": slot, "camera": name, "frame_id": frame}
        for field, length, output in (
            ("K", 9, "K_max_abs_delta"),
            ("T_cam_ego", 16, "T_cam_ego_max_abs_delta"),
        ):
            a, b = (record[field][slot * length:(slot + 1) * length] for record in (left, right))
            row[output] = max(abs(x - y) for x, y in zip(a, b))
        row["image_fingerprints_equal"] = (
            int(left["image_fnv1a64"][slot], 16) == int(right["image_fnv1a64"][slot], 16)
        )
        rows.append(row)
    return {
        "left_stamp_ns": left["stamp_ns"],
        "right_stamp_ns": right["stamp_ns"],
        "scope": "reported camera tensors only; fingerprints are non-cryptographic",
        "slots": rows,
        "matching_receipts": all(
            row["image_fingerprints_equal"]
            and not row["K_max_abs_delta"]
            and not row["T_cam_ego_max_abs_delta"]
            for row in rows
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_log", type=Path)
    parser.add_argument("right_log", type=Path)
    parser.add_argument("--left-stamp-ns", required=True, type=int)
    parser.add_argument("--right-stamp-ns", required=True, type=int)
    args = parser.parse_args()
    try:
        report = compare(
            load_receipt(args.left_log, args.left_stamp_ns),
            load_receipt(args.right_log, args.right_stamp_ns),
        )
    except (ValueError, OSError, OverflowError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["matching_receipts"])


if __name__ == "__main__":
    raise SystemExit(main())
