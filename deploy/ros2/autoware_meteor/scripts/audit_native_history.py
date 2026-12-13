#!/usr/bin/env python3
"""Cross-check logged METEOR2 inputs against synchronized sensor odometry."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np


def history(t, x, y, yaw, vx):
    """Reference implementation of rmap_inputs and causal_acc in bevlane/dataset.py."""
    at = t[-1] - 0.5 * np.arange(10)
    px, py, angle = [np.interp(at, t, v) for v in (x, y, np.unwrap(yaw))]
    speed = np.hypot(np.diff(px), np.diff(py)) / 0.5
    rate = -np.diff(angle) / 0.5
    accel = (speed[:-1] - speed[1:]) / 0.5
    accel[at[2:] < t[0] - 1e-6] = 0.
    rows = np.column_stack((speed[:-1] / 10., np.clip(accel, -8., 8.) / 3.,
                            np.clip(rate[:-1], -2., 2.) / 0.5,
                            np.clip(rate[:-1] / speed[:-1].clip(min=0.1), -0.5, 0.5) / 0.1))
    rows[at[1:9] < t[0] - 1e-6] = 0.
    acc = 0.
    if t[-1] - 0.4 >= t[0] - 1e-6:
        acc = np.clip((vx[-1] - np.interp(t[-1] - 0.4, t, vx)) / 0.4, -8., 8.)
    return np.r_[vx[-1], acc, rows.ravel()]


def check_clock(row, ticks):
    """Compare only the retained exposure window, not the latest received odometry."""
    ns = row["stamp_ns"]
    # Do not assign nanosecond precision to lossy epoch-scale seconds.
    if any(type(t["sim"]) not in (int, float) or t["sim"] < 0 or math.ulp(t["sim"]) > 1e-9
           or math.ulp(t["sim"] * 1e9) > 1 for t in ticks):
        raise ValueError("history_clock requires resolvable simulator seconds")
    times = [int(t["sim"] * 1e9) for t in ticks]
    gaps = [b - a for a, b in zip(times, times[1:])]
    clock = row.get("history_clock")
    if not times or not isinstance(clock, dict) or any(type(v) is not int for v in clock.values()):
        raise ValueError(f"missing or invalid history_clock at {ns}")
    span = times[-1] - times[0]
    expected = dict(count=len(times), first_ns=times[0], last_ns=times[-1], span_ns=span,
                    min_gap_ns=min(gaps, default=0), max_gap_ns=max(gaps, default=0))
    if (clock != expected or times[-1] != ns or row["odometry_ns"] != ns or row["age_s"] != 0
            or len(times) != row["samples"] or (gaps and min(gaps) <= 0)
            or expected["max_gap_ns"] > 500_000_000
            or (len(times) > 2 and times[-1] - times[1] > 5_000_000_000)
            or row["span_s"] != float(format(span / 1e9, ".9g"))):
        raise ValueError(f"inconsistent retained history_clock at {ns}")
    # Same 1 us coverage convention as the node, before 9-significant-digit logging.
    return times, span >= 4_499_999_000


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key in native clock audit")
    return fields


def audit(run, pilot_log, *, require_history_clock=False):
    hook = unique_fields if require_history_clock else None
    decoder = json.JSONDecoder(object_pairs_hook=hook)
    entries = [decoder.raw_decode(line.split("native_io ", 1)[1])[0]
               for line in pilot_log.read_text().splitlines() if "native_io {" in line]
    if not entries:
        raise ValueError(f"no native_io records in {pilot_log}")
    ticks = [json.loads(line, object_pairs_hook=hook) for line in (run / "ticks.jsonl").read_text().splitlines()]
    lookup = {int(t["sim"] * 1e9): i for i, t in enumerate(ticks)}
    if require_history_clock:
        tick_counts = Counter(int(t["sim"] * 1e9) for t in ticks)
    odom = np.array([[int(t["sim"] * 1e9) / 1e9, t["x"], t["y"], np.radians(t["yaw"]),
                      np.float32(t["vx"])] for t in ticks])
    slots = defaultdict(list)
    with (run / "camera_frames.csv").open() as file:
        for row in csv.DictReader(file):
            if row["publish_ns"]:
                slots[int(row["stamp_ns"])].append(int(row["slot"]))
    cameras = set(slots)
    incomplete = [stamp for stamp in cameras if sorted(slots[stamp]) != list(range(8))]
    with (run / "planning.csv").open() as file:
        counts = defaultdict(Counter)
        for row in csv.DictReader(file):
            counts[row["component"]][int(row["stamp_ns"])] += 1
    observed = set(counts["meteor"])
    candidates = set(counts["candidate"])
    native_queue = "routed_ready" in entries[0]
    if require_history_clock and not native_queue:
        raise ValueError("history_clock requires native receipts")

    def covered(row):
        return row["full_history"] if require_history_clock else row["span_s"] >= 4.5 - 1e-6

    ready = set()
    previous = -1
    previous_first = -1
    errors, seen = [], set()
    complete = nonzero = 0
    routed = []
    for entry in entries:
        stamp = entry["stamp_ns"]
        if require_history_clock and (
                any(type(entry.get(k)) is not int for k in ("stamp_ns", "samples", "odometry_ns"))
                or any(type(entry.get(k)) is not bool for k in ("full_history", "routed_ready"))
                or type(entry.get("span_s")) not in (float, int)
                or type(entry.get("age_s")) not in (float, int)
                or tick_counts[stamp] != 1 or not 1 <= entry["samples"] <= lookup[stamp] + 1):
            raise ValueError("invalid native clock record")
        if stamp in seen or stamp not in cameras or not 0 <= entry["age_s"] <= 1e-6:
            raise ValueError(f"unsynchronized frame {stamp}")
        if stamp <= previous:
            raise ValueError(f"nonmonotonic output {stamp} after {previous}")
        previous = stamp
        seen.add(stamp)
        i = lookup[stamp]
        if native_queue:
            if entry["odometry_ns"] != stamp:
                raise ValueError(f"incorrect odometry stamp for {stamp}")
            if require_history_clock:
                window, full = check_clock(entry, ticks[i + 1 - entry["samples"]:i + 1])
                # One native consumer: trim/reset can advance but never restore a discarded row.
                if window[0] < previous_first:
                    raise ValueError(f"retained history front moved backwards at {stamp}")
                previous_first = window[0]
            else:
                full = covered(entry)
            if entry["full_history"] != full:
                raise ValueError(f"incorrect history coverage flag for {stamp}")
            if entry["routed_ready"] != (entry["full_history"] and entry["route"][-1] == 1):
                raise ValueError(f"incorrect route gate for {stamp}")
            if entry["routed_ready"]:
                ready.add(stamp)
        n = entry["samples"]
        p = odom[i + 1 - n:i + 1].T
        if require_history_clock:
            p = p.copy()
            p[0] = [(t - stamp) / 1e9 for t in window]
            if not np.isfinite(p).all():
                raise ValueError(f"non-finite reference at {stamp}")
        if p.shape[1] != n or abs(p[0, -1] - p[0, 0] - entry["span_s"]) > 1e-6:
            raise ValueError(f"incomplete odometry sequence at {stamp}")
        expected = history(*p)
        actual = np.r_[entry["v0"], entry["acc"], entry["ego_hist"]]
        if not np.isfinite(actual).all() or not np.isfinite(entry["ego"] + entry["route"]).all():
            raise ValueError(f"non-finite record at {stamp}")
        if entry["mode"] != int(np.argmax(entry["ego"][36:39])):
            raise ValueError(f"selected mode is not the argmax at {stamp}")
        errors.append(abs(expected - actual))
        complete += covered(entry)
        nonzero += any(entry["ego_hist"])
        if len(entry["route"]) != 13 or len(entry["ego"]) != 42 or len(entry["ego_hist"]) != 32:
            raise ValueError(f"unexpected tensor dimensions at {stamp}")
        if entry["route"][-1] == 1:
            routed.append(entry)
        elif any(entry["route"]):
            raise ValueError(f"invalid route mask at {stamp}")
    e = np.max(errors, axis=0)
    def stats(values):
        return dict(min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)))

    route_stats = {}
    if routed:
        modes = np.array([r["mode"] for r in routed])
        raw = np.array([r["ego"][:36] for r in routed]).reshape(-1, 3, 6, 2)
        chosen = raw[np.arange(len(raw)), modes]
        route_stats = dict(
            complete_history=sum(covered(r) for r in routed),
            nonzero_history=sum(any(r["ego_hist"]) for r in routed),
            minimum_span_s=min(r["span_s"] for r in routed),
            mode_counts=np.bincount(modes, minlength=3).tolist(),
            first_lookahead_m=stats([10 * np.hypot(*r["route"][:2]) for r in routed]),
            v0_mps=stats([r["v0"] for r in routed]),
            acc_mps2=stats([r["acc"] for r in routed]),
            x_0_5s_m=stats(chosen[:, 0, 0]), x_3s_m=stats(chosen[:, -1, 0]),
            max_candidate_x_3s_m=stats(raw[:, :, -1, 0].max(axis=1)),
        )
    missing = cameras - seen
    prefix = {s for s in missing if s < min(seen)}
    duplicates = sum(v - 1 for v in counts["meteor"].values())
    gate = {}
    if native_queue:
        gate = dict(
            ready=len(ready), candidates=len(candidates),
            candidates_outside_gate=len(candidates - ready),
            ready_without_candidate=len(ready - candidates),
            duplicate_candidates=sum(v - 1 for v in counts["candidate"].values()),
            queue_depth_max=max(r["queued"] for r in entries),
            queue_drops=max(r["dropped"] for r in entries),
            duplicates=max(r["duplicates"] for r in entries),
            late=max(r["late"] for r in entries),
            wait_ms=stats([r["wait_ms"] for r in entries]))
    if require_history_clock:
        gate["retained_clock"] = dict(
            checked=len(entries), max_gap_ns=max(r["history_clock"]["max_gap_ns"] for r in entries))
    coverage = dict(startup_missing=len(prefix), later_missing_ns=sorted(missing - prefix),
                    incomplete_camera_groups=len(incomplete), duplicate_outputs=duplicates,
                    full_camera_coverage=not missing and not incomplete and not duplicates)
    history_ok = bool(max(e) < 1e-5 and seen == observed and complete and not duplicates)
    # Old traces only logged inputs. Preserve their history check and expose
    # camera loss separately. Require complete coverage for exact-queue runs.
    queue_ok = not native_queue or (
        coverage["full_camera_coverage"] and not gate["queue_drops"]
        and not gate["late"] and not gate["duplicates"]
        and not gate["candidates_outside_gate"] and not gate["ready_without_candidate"]
        and not gate["duplicate_candidates"])
    return dict(run=run.name, inferences=len(entries), camera_groups=len(cameras),
                max_odometry_age_s=max(r["age_s"] for r in entries),
                published_trajectories=len(observed), trajectory_stamp_mismatches=len(seen ^ observed),
                full_history=complete, nonzero_history=nonzero, route_present=len(routed),
                routed=route_stats,
                max_abs_error=dict(v0=e[0], acc=e[1], ego_hist=max(e[2:])),
                coverage=coverage, synchronization=gate,
                history_passed=history_ok, passed=history_ok and queue_ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot-log", type=Path)
    parser.add_argument("--require-history-clock", action="store_true",
                        help="require exact retained-window summaries vs projected simulator ticks")
    args = parser.parse_args()
    result = audit(args.run, args.pilot_log or args.run.parent / "logs" / f"{args.run.name}-pilot.log",
                   require_history_clock=args.require_history_clock)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result["passed"]))
