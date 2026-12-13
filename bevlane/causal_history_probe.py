"""Diagnostic only: raw T4 keyframe clock -> RMAP32 and causal acceleration.

No legacy manifest, ego_motion.npz, environment switches, model or training imports.
The caller supplies one fresh scene's sample/sample_data/ego_pose JSON rows.
See causal_history_probe.md for assumptions and limits.
"""
import hashlib
import json
import math

import numpy as np


# Changing the timing, normalization, pose or v0 contract requires a new key.
_PROFILE = "t4-lidar-us/v1:xyyaw-f32:trail5-legacy:hist32-500ms:acc400ms:gap500ms"


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _index(rows, field):
    by_id = {}
    for row in rows:
        key = row.get(field)
        _check(type(key) is str and key and key not in by_id, "missing/duplicate " + field)
        by_id[key] = row
    return by_id


def _track(samples, sample_data, ego_poses):
    """Strict subset of extract_gt.load_scene_light: one complete dense chain."""
    by_id = _index(samples, "token")
    poses = _index(ego_poses, "token")
    lidar = _index((r for r in sample_data if r.get("is_key_frame") is True
                    and r["filename"].split("/")[1:2] == ["LIDAR_CONCAT"]), "sample_token")
    _check(len(by_id) >= 5 and by_id.keys() == lidar.keys(), "incomplete keyframes")
    roots = [s for s in samples if s["prev"] == ""]
    _check(len(roots) == 1, "expected one sample chain")
    token, prev = roots[0]["token"], ""
    keys, xyz = [], []
    while token:
        s, ld = by_id[token], lidar[token]
        _check(s["prev"] == prev and len(keys) < len(by_id), "broken sample chain")
        stamp = ld.get("timestamp")
        _check(type(stamp) is int and 10**15 <= stamp <= np.iinfo(np.int64).max // 1000,
               "expected epoch microseconds as a JSON integer")
        ep = poses[ld["ego_pose_token"]]
        keys.append((token, ep["token"], stamp))
        x, y = ep["translation"][:2]
        w, i, j, k = ep["rotation"]
        xyz.append((x, y, np.arctan2(2 * (i * j + w * k), 1 - 2 * (j * j + k * k))))
        prev, token = token, s["next"]
    _check(len(keys) == len(by_id), "disconnected samples")
    return keys, np.asarray(xyz, dtype=np.float64)


def _legacy_speed(stamps, xy):
    # Preserve extract_ego's v0, including its float-seconds backward differences.
    # d[0]=d[1] is NOT causal at row 0: never emit speed, and acceleration
    # needs >= 400 ms of past support before referencing this boundary value.
    dt = np.diff(stamps * 1e-6)
    delta = np.diff(xy, axis=0) / np.maximum(dt[:, None], 1e-3)
    speed = np.hypot(delta[:, 0], delta[:, 1])
    c = np.r_[0., np.cumsum(np.r_[speed[0], speed])]
    idx = np.arange(1, len(stamps) + 1)
    lo = np.maximum(idx - 5, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class ClockProbe:
    """Fresh, in-memory reference. The key identifies a build, not a model input."""

    def __init__(self, scene, stride, samples, sample_data, ego_poses):
        _check(type(scene) is str and scene, "missing scene")
        _check(type(stride) is int and stride > 0, "expected positive integer stride")
        keys, track = _track(samples, sample_data, ego_poses)
        stamps = np.asarray([k[2] for k in keys], dtype=np.int64)
        _check(np.isfinite(track).all(), "non-finite pose")
        _check((np.diff(stamps) >= 1000).all() and (np.diff(stamps) <= 500000).all(),
               "invalid or discontinuous raw clock")
        selected = stamps[::stride]
        _check(len(selected) >= 2 and (np.diff(selected) <= 500000).all(),
               "strided history crosses a reset")
        track[:, 2] = np.unwrap(track[:, 2])
        v0 = _legacy_speed(stamps, track[:, :2])
        self.pose = track[::stride].astype(np.float32)
        self.v0 = v0[::stride].astype(np.float32)
        self.us = selected.copy()
        _check(np.isfinite(self.pose).all() and np.isfinite(self.v0).all(), "invalid inputs")
        h = hashlib.sha256(json.dumps([_PROFILE, scene, stride, keys]).encode())
        for a in (track, self.us, self.pose, self.v0):
            h.update(str((a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
            a.flags.writeable = False
        self.key = h.hexdigest()

    def features(self, fi, *, stamp_us, key):
        """Match a selected row by exact stamp. No interpolation across the query."""
        _check(type(fi) is int and 0 <= fi < len(self.us), "invalid frame")
        _check(type(key) is str and key == self.key, "wrong scene, profile, stride or source")
        _check(type(stamp_us) in (int, np.int64) and int(stamp_us) == int(self.us[fi]),
               "missing or mismatched epoch microseconds")
        if fi == 0:  # don't even read the noncausal first v0
            return np.zeros(32, np.float32), np.float32(0)
        # Subtract integer epochs before casting; mirror native 1 us *float* guard.
        t = (self.us[:fi + 1] - self.us[fi]) / 1e6

        def at(q):
            if q < t[0] - 1e-6:
                return None
            j = int(np.searchsorted(t, q))
            if j == 0 or t[j] == q:
                return (*self.pose[j].astype(float), float(self.v0[j]))
            r = (q - t[j - 1]) / (t[j] - t[j - 1])
            x, y, a = self.pose[j - 1].astype(float)
            u, v, b = self.pose[j].astype(float)
            s = float(self.v0[j - 1])
            return (x + r * (u - x), y + r * (v - y),
                    a + r * _wrap(b - a), s + r * (float(self.v0[j]) - s))

        p = [at(-.5 * k) for k in range(10)]
        vel = []
        for a, b in zip(p, p[1:]):
            if b is None:
                break
            vel.append((math.hypot(a[0] - b[0], a[1] - b[1]) / .5, _wrap(a[2] - b[2]) / .5))
        hist = np.zeros((8, 4), np.float32)
        for k, (speed, yr) in enumerate(vel[:8]):
            ac = (speed - vel[k + 1][0]) / .5 if k + 1 < len(vel) else 0.
            hist[k] = (speed / 10., np.clip(ac, -8., 8.) / 3., np.clip(yr, -2., 2.) / .5,
                       np.clip(yr / max(speed, .1), -.5, .5) / .1)
        old = at(-.4)
        acc = (p[0][3] - old[3]) / .4 if old is not None else 0.
        return hist.ravel(), np.float32(np.clip(acc, -8., 8.))
