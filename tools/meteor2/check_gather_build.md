# Offline Gather build witness check

`meteor_infer --onnx` can reuse a filename-matched TensorRT cache before it
reads the ONNX. With `--engine` it loads the plan directly, as does the ROS
node given an engine path. A model release checksum or a repeatable plan hash
alone does not bind a plan to the claimed graph.

Use this optional POSIX check **only** with a contemporaneous build witness
from a trusted external build process and independently approved pins. Never
derive approval from the artifacts or a witness supplied alongside them.
Without these records, provenance is **unknown**. This tool neither creates
witnesses nor changes any build, cache, launch, model or ROS default.

From an immutable offline snapshot containing the three regular files, use
bare filenames (no paths, symlinks or hardlinks):

```sh
python3 -IB /path/to/tools/meteor2/check_gather_build.py evidence.json model.onnx plan.engine \
  --witness-sha256 "$TRUSTED_WITNESS" --profile-sha256 "$EXPECTED_PROFILE" \
  --build-sha256 "$EXPECTED_BUILD"
```

## Witness contract

Strict UTF-8 JSON object (≤8192 bytes) with exactly `schema` =
`meteor2-gather-mixed/v1`, `profile`, and `build`. No duplicates, paths or
extensions. All hashes are lowercase SHA-256 hex; an all-zero pin is invalid.
The witness pin covers its exact bytes. The profile and build pins each cover
the corresponding JSON object serialized as sorted keys, ASCII, compact
separators (`,` and `:`), no trailing newline. See `canonical()` and the tiny
non-model fixture in `test_check_gather_build.py`.

* **profile**: `checkpoint_sha256`, `exporter_sha256` (source closure),
  `export_flags_sha256` (resolved arguments, environment and model options),
  `preprocessing_sha256` (camera order, effective pack and ego transforms),
  `io_manifest_sha256` (complete binding inventory), `inputs` and
  `required_outputs` (exact `INPUTS` and `OUTPUTS` maps; dtype then integer
  dimensions; seven static Gather inputs and two required ego heads), and
  `onnx` (single-file, no external weights).
* **build**: `profile_sha256` (must equal the expected profile pin),
  `builder_sha256`, `build_flags_sha256` (resolved flags and precision policy),
  `toolchain_sha256` (build dependencies including CUDA, TensorRT and plugins),
  `accelerator_sha256` (record of target GPU, architecture and driver),
  `precision` = `mixed`, `tensorrt` (three or four dotted decimal components)
  and `engine`.
* **onnx**, **engine**: each exactly `bytes` (positive integer) and `sha256`.
  The approved profile/build pins include these artifact identities.

Exit 0 (`CLAIMS_MATCH_ONLY`) means only that the pinned claims and supplied
artifact bytes match. Mismatch or missing evidence fails closed (exit 2).
Only the two binaries and the given witness are read as data. The checker
does not parse binaries, verify metadata preimages, authenticate the issuer,
prove the build occurred, inspect actual bindings, test numerical behavior
or authorize execution. Keep external authorization and runtime checks.
Run the synthetic tests directly with `python3 -IB test_check_gather_build.py`
and `python3 -OIB test_check_gather_build.py` from this directory.
