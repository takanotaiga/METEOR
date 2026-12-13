# RMAP32 raw-clock reference (offline, synthetic validation only)

Run from the repository root with NumPy installed:

```sh
python -m unittest -v bevlane.test_causal_history_probe
```

No trainer, dataset, runtime, checkpoint or extraction default imports this probe.
It neither accepts a legacy NPZ nor writes a cache. `ClockProbe(scene, stride,
samples, sample_data, ego_poses)` takes one **fresh**, complete annotation chain.
`probe.features(fi, stamp_us=raw_stamp, key=probe.key)` returns only
`(float32[32] history, float32 acceleration)` at the selected keyframe. The
caller must pass the original selected integer microsecond stamp. The SHA-256
build key covers the scene, stride, profile, ordered sample / pose token and
stamp ledger, raw pose sequence and typed inputs. It guards accidental reuse,
not authenticity. Whole-scene validation and hashing are offline; feature
values use rows through `fi` only. No max-displacement or whole-scene cadence
estimate enters the features.

## Why this stays separate

- At `c7cd5d6`, `bevlane/extract_gt.py` iterates `ordered[::stride]`, can
  skip frames, and writes only frame number and derived GT/image names per
  entry. Its default stride is 5. `bevlane/extract_ego.py` defaults to 2,
  converts LIDAR_CONCAT keyframe timestamps to float seconds and saves no
  exact stamps or tokens. Neither an index nor a zero-filled slot proves
  which source observation was used. Do not retroactively attach a clock.
- `bevlane/dataset.py:causal_acc` and `rmap_inputs` can infer a scene-wide
  cadence from motion. Here history uses ten half-second pose queries and
  acceleration uses a 0.4 s speed difference. Both subtract integer epochs
  before converting to relative seconds and preserve the native float guard
  from `deploy/ros2/autoware_meteor/lib/utils.cpp`. The speed calculation
  intentionally retains the original float-seconds derivative and trailing
  box to isolate alignment. Its initial speed repeats the first difference:
  never use it as a causal row-zero speed. Row-zero outputs here are both zero.
- This strict test profile requires one LIDAR_CONCAT keyframe per sample,
  JSON integer epoch microseconds in the supported range, raw steps of
  1–500 ms and selected gaps at most 500 ms. It rejects broken histories
  instead of learning a fill policy. The timestamp is the LiDAR observation,
  not evidence of shutter, pose acquisition or vehicle-bus time.
- Not supported: sparse or mixed-source caches, KITScenes, `past64`,
  `ae2e_hist.npz` overrides, dropout, route/map or supervision. No claim
  about causal route features, model compatibility or physical performance.

Before any loader integration: use a separately authorized real scene, bind
fresh image/GT and ego extraction to the same scene, stride, tokens, timestamps
and source version **before** any skip, verify byte parity of unchanged
inputs/labels, and test independent scenes against native synchronized inputs.
Never train on a partly migrated cache or substitute a nominal clock.
