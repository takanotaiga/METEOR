#!/usr/bin/env python3
"""Compare one explicitly paired, strict METEOR receipt from each ROS log."""

import argparse
import json
import math
from pathlib import Path
import re
import sys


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


# --include-dynamic: enable both receipt stamps at the same exposure on each
# run. The two explicit selections need not use the same absolute epoch.
_DYNAMIC = "gather_dynamic_receipt {"
_LABEL = re.compile(r"\bgather_(?:dynamic_)?receipt\b")
_SOURCE = "meteor_rt_h2d_host_checked"
_COUNTS = {"v0": 1, "acc": 1, "ego_hist": 32, "route": 13}
_FLAGS = ("path_used", "full_history", "routed_ready")
_INTS = ("schema", "stamp_ns", "odometry_ns", "history_start_ns", "route_ns", "samples")


def _dynamic(record):
    if (
        set(record) != {*_INTS, *_FLAGS, *_COUNTS, "source", "encoding"}
        or any(type(record[k]) is not int for k in _INTS)
        or any(type(record[k]) is not bool for k in _FLAGS)
        or record["schema"] != 1
        or record["source"] != _SOURCE
        or record["encoding"] != "ieee754_binary32_hex_msb_first"
    ):
        raise ValueError("invalid dynamic schema, flags or host source")

    stamp, start, route = (record[k] for k in ("stamp_ns", "history_start_ns", "route_ns"))
    samples = record["samples"]
    if not 0 < start <= stamp < 2**63 or stamp != record["odometry_ns"]:
        raise ValueError("inconsistent dynamic stamp")
    # Compare the declared full_history flag. Rounded seconds at the producer
    # cannot reliably be reconstructed from the integer endpoints near the gate.
    if (
        not 1 <= samples <= stamp - start + 1 or (samples == 1) != (start == stamp)
        or not 0 <= route <= stamp or record["path_used"] != (route != 0)
    ):
        raise ValueError("inconsistent dynamic history or route timing")

    words = {}
    for field, count in _COUNTS.items():
        item = record[field]
        if (
            type(item) is not dict or set(item) != {"count", "bits"}
            or type(item["count"]) is not int or item["count"] != count
            or type(item["bits"]) is not str or len(item["bits"]) != count * 8
            or not re.fullmatch("[0-9a-f]+", item["bits"])
        ):
            raise ValueError(f"invalid dynamic {field} count or bits")
        words[field] = [int(item["bits"][i:i + 8], 16) for i in range(0, count * 8, 8)]
        if any((v & 0x7f800000) == 0x7f800000 for v in words[field]):
            raise ValueError(f"non-finite dynamic {field}")

    # A selected path can have no usable segment. route_features() then
    # returns all zeros, just as when the worker has no path.
    valid = words["route"][-1] == 0x3f800000
    if (
        (valid and not record["path_used"]) or (not valid and any(words["route"]))
        or record["routed_ready"] != (record["full_history"] and valid)
    ):
        raise ValueError("inconsistent dynamic route state")
    state = {k: record[k] for k in (*_FLAGS, "samples")}
    state.update(history_span_ns=stamp - start, route_age_ns=stamp - route if route else None)
    return state, words


def _axis(field, index):
    # Native tensor order from ego_history() and route_features() in lib/utils.cpp.
    if field == "ego_hist":
        axis = ("speed", "acceleration", "yaw_rate", "curvature")[index % 4]
        return f"row{index // 4}.{axis}"
    if field == "route":
        if index == 12:
            return "valid"
        distance = (5, 10, 15, 20, 30, 50)[index // 2]
        return f"{distance}m.{'xy'[index % 2]}"
    return field


def _compare_both(left, right):
    report = compare(left[0], right[0])
    (a, x), (b, y) = left[1], right[1]
    differences = {
        field: [
            {"index": i, "axis": _axis(field, i), "xor_hex": f"{u ^ v:08x}"}
            for i, (u, v) in enumerate(zip(x[field], y[field])) if u != v
        ]
        for field in _COUNTS
    }
    report["scope"] = (
        "reported camera fingerprints (non-cryptographic), calibration and host arguments only; "
        "does not authenticate logs, clocks, device transfers or physical equivalence"
    )
    report["dynamic"] = {
        "source": _SOURCE,
        "left_state": a, "right_state": b,
        "state_mismatches": [k for k in a if a[k] != b[k]],
        "bit_mismatches": differences,
    }
    report["matching_receipts"] = report["matching_receipts"] and a == b and not any(differences.values())
    return report


def load_receipt(path, stamp, *, include_dynamic=False):
    if type(stamp) is not int or stamp <= 0:
        raise ValueError("expected stamp must be a positive integer")
    selected = dynamic = None
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    with Path(path).open(encoding="utf-8") as log:
        for line in log:
            marker = MARKER
            if include_dynamic:
                names = _LABEL.findall(line)
                if not names:
                    continue
                marker = names[0] + " {"
                if len(names) != 1 or marker not in line:
                    raise ValueError("malformed or merged Gather receipt")
            if marker not in line:
                continue
            payload = line.split(marker, 1)[1]
            # A colored ROS log can end in an ANSI reset. Decode the entire
            # record so merged log lines cannot hide a second observation.
            record = decoder.decode("{" + payload.rstrip(" \t\r\n").removesuffix("\x1b[0m"))
            recorded_stamp = record.get("stamp_ns")
            if type(recorded_stamp) is not int or recorded_stamp <= 0:
                raise ValueError("invalid logged stamp")
            if recorded_stamp != stamp:
                continue
            if marker == _DYNAMIC:
                if dynamic is not None:
                    raise ValueError(f"duplicate dynamic receipt at stamp {stamp}")
                dynamic = _dynamic(record)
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
    if include_dynamic:
        if set(selected) != {"schema", "stamp_ns", "width", "height", "frame_id_hex",
                             "image_fnv1a64", "K", "T_cam_ego"} or any(
            type(selected[k]) is not int for k in ("width", "height")
        ):
            raise ValueError("invalid paired camera schema")
        # max_digits10 decimal spelling of the largest finite binary32.
        if any(abs(x) > 3.40282347e38 for k in ("K", "T_cam_ego") for x in selected[k]):
            raise ValueError("paired camera calibration outside binary32 range")
        if dynamic is None:
            raise ValueError(f"missing dynamic receipt at stamp {stamp}")
        return selected, dynamic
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
    # Preserve the optical CLI (including help); never opt in via an abbreviation.
    parser.set_defaults(include_dynamic=False)
    if "--include-dynamic" in sys.argv[1:]:
        parser.add_argument("--include-dynamic", action="store_true",
                            help="also require matched-stamp Gather dynamic host receipts")
    args = parser.parse_args()
    try:
        comparator = _compare_both if args.include_dynamic else compare
        report = comparator(
            load_receipt(args.left_log, args.left_stamp_ns, include_dynamic=args.include_dynamic),
            load_receipt(args.right_log, args.right_stamp_ns, include_dynamic=args.include_dynamic),
        )
    except (ValueError, OSError, OverflowError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["matching_receipts"])


if __name__ == "__main__":
    raise SystemExit(main())
