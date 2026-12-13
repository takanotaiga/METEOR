# Checking one camera's cached intrinsics (optional)

Use this **before** trusting an `extract_gt` / `add_narrow_cams` camera manifest.
The script is standalone; conversion, training and inference do not invoke it.
It never opens image paths, repairs K or proposes a transform.

```sh
python3 bevlane/cache_intrinsics_check.py --witness-sha256 "$TRUSTED_SHA256" witness.json < manifest.json
python3 -m unittest bevlane.test_cache_intrinsics_check
```

The CLI requires POSIX nonblocking, no-follow and no-controlling-terminal
open flags. Supply a regular witness file (no final symlink), at most 64 KiB,
and a converter manifest of at most 32 MiB on stdin. Both limits apply to
raw bytes including whitespace. Larger inputs fail before hashing or parsing.
The in-memory `check` API expects caller-bounded byte strings.

Exit 0 means the selected frame and slot are consistent **only with the supplied
evidence**; HOLD is nonzero. Use an independently supplied digest of the exact
UTF-8 witness bytes, not a digest generated from a file of unknown origin. This
does not authenticate the witness or prove what images contain. An untrusted
or unavailable witness is not a pass.

## Evidence required

See the synthetic `example` and `pack` functions in the tests for a complete
row. The external witness pins the entire raw converter manifest by SHA-256.
It names `scene`, `camera` and `frame` (the frame ID, not list offset).
All five records must refer to that camera exposure:

- `source`: original asset digest, width, height and pixel plane from independent
  decoded evidence or a trusted source record. Do **not** copy the dimensions
  from the converter's input metadata.
- `calibration`: calibration ID, its explicitly known pinhole raster and K,
  tied to that asset. `mapping: identity` attests the same pixel plane, including
  orientation and coordinates. Equal dimensions alone do not establish that.
- `declared`: width and height actually present in the source sample metadata,
  linked to that asset and calibration ID. No defaults, even at 2880×1860.
- `conversion`: trace linking the same input and calibration to the cached
  image name and digest. Only full-frame AREA scaling with no other transform.
- `decoded_cache`: independently witnessed output dimensions, orientation
  and digest. The manifest stores `img_hw` in **height, width** order.

Only the original converter format, before extra supervision fields, is
supported. K is the converter's JSON encoding of a NumPy float64 matrix:
multiply each of the first two rows by its own output/input ratio, then
`tolist()` and `json.dump`. Stored entries must round-trip to those exact
binary64 floats, not a rounded float32 or integer rewrite. Odd rasters are
valid. Crop, orientation changes, binning, a scaled calibration plane, cache
upsampling and unrecognized fields are unsupported. Check every exposure
individually; one success says nothing about the rest of a scene, extrinsics,
lens distortion, training input selection or sim-to-real fidelity.
