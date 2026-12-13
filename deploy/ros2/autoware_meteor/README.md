# autoware_meteor

ROS 2 node that runs the METEOR family with TensorRT and publishes every head as ROS topics: 3D
objects with predicted futures, ego plan and command, traffic light state, BEV lane map, risk field,
3D semantic occupancy, and per-camera 2D detections, segmentation and depth.

Default model: **METEOR2, Gather form** (`AutowareFoundation/meteor2` on Hugging Face: 8 cameras at
1152×648, ego-motion history input, 6 s ego path, no LiDAR). The METEOR v157 engines (768×432, optional
LiDAR) still run: the node picks the decode from the engine's tensors (`ego_path_6s` present = METEOR2).

- Composable node `autoware::meteor::MeteorNode`, standalone executable `autoware_meteor_node`.
- Reuses the METEOR runtime in `deploy/cpp` (`meteor_rt.{hpp,cpp}`, `decode.{hpp,cpp}`); CMake compiles
  them from `../../cpp` (cache variable `METEOR_CPP_DIR`).
- Design notes and progress: `IMPLEMENTATION_PLAN.md` at the repository root.

## Requirements

| Item | Version used / required | Notes |
|---|---|---|
| OS | Ubuntu 24.04, x86_64 | Orin (aarch64) not built with this package yet |
| ROS 2 | Jazzy | |
| Autoware workspace | `pilot-auto.x2` install (overlay) | provides `autoware_cmake`, `autoware_perception_msgs`, `autoware_planning_msgs`, `autoware_vehicle_msgs`, `autoware_internal_debug_msgs`, `tier4_perception_msgs` |
| CUDA | 12.8 (`/usr/local/cuda`) | any CUDA 12.x matching your TensorRT build should work; only 12.8 tested |
| TensorRT | 10.8.0.43 (C++ libs + headers, `libnvinfer`, `libnvinfer_plugin`, `libnvonnxparser`) | ≥ 8.6 can build the engine; the node was only tested with 10.8. No Python `tensorrt` or `trtexec` needed |
| GPU / driver | RTX 4090, driver 620.70 | METEOR2: mixed fp16 / fp32 engine; v157: fp16 |
| OpenCV | 4.6 (`core`, `imgproc`) | system package |
| Compiler / CMake | GCC 13.3, CMake ≥ 3.14 (3.28 used) | C++17 |

Without CUDA or TensorRT, CMake prints a warning and skips the package. A TensorRT engine is tied to
the GPU architecture and the TensorRT version that built it: build it on the target machine.

### Engine

The engine is not distributed. METEOR2 (default):

```bash
# from the repository root; needs deploy/cpp built (meteor_infer target)
hf download AutowareFoundation/meteor2 --local-dir models/meteor2 --exclude "media/*"
(cd models/meteor2 && sha256sum -c SHA256SUMS --ignore-missing)
deploy/cpp/build/meteor_infer --mixed --onnx models/meteor2/meteor2_gather.onnx --t4d /nonexistent
# -> models/meteor2/meteor2_gather_mixed.engine (~1 min; the tool then exits on the missing scene: expected)
```

`--mixed` keeps the convolutions in fp16 and pins every other compute layer to fp32. METEOR2 computes
its lift geometry in the graph (projection, pixel coordinates up to 1152, `Round`, `GridSample`,
normalising sums): a plain fp16 engine gives NaN `ego` / `tl` and a wrong BEV; `--fp32` is correct but
slower (infer 47 ms vs 32 ms). Use the Gather form only: the NPU form has no `K` / `T_cam_ego` input.

| METEOR2 ONNX | Inputs | Use |
|---|---|---|
| `meteor2_gather.onnx` | `imgs [1,8,3,648,1152]` u8, `K`, `T_cam_ego`, `v0`, `acc [1,1]`, `ego_hist [1,32]`, `route [1,13]` | camera only with optional route guidance |

METEOR v157 (fp16, ~10 min, one time):

```bash
deploy/cpp/build/meteor_infer --onnx models/meteor_v157c3Z_lidar.onnx --t4d /nonexistent
# -> models/meteor_v157c3Z_lidar_fp16.engine
```

| v157 ONNX | Inputs | Use |
|---|---|---|
| `meteor_v157c3Z.onnx` (released) | `imgs`, `K`, `T_cam_ego`, `v0` | camera only |
| `meteor_v157c3Z_lidar.onnx` (local re-export, default) | + `lidar_bev [1,4,400,250]`, `lidar_flag [1]` | camera + LiDAR; with no cloud it gives the same results as the released ONNX |

The LiDAR ONNX is re-exported from `models/meteor_v157.pt` (needs `torch`, `torchvision`, `onnx`):

```bash
python3 deploy/export_onnx.py --ckpt models/meteor_v157.pt --model v52 --n-cams 8 \
  --drop unk,pl,flow --uint8-in --argmax-out --lane-logits \
  --seg-bias "1:0.5,3:1.5,4:1.0,5:0.6,6:0.5" --no-hist --depth-mean --with-lidar --no-intent \
  --out models/meteor_v157c3Z_lidar.onnx
```

## Build

```bash
source /opt/ros/jazzy/setup.bash
source ~/pilot-auto.x2/install/setup.bash
cd deploy/ros2
colcon build --base-paths autoware_meteor --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
./build/autoware_meteor/test_meteor_utils   # CPU unit tests of the decoders / raster
```

## Run

```bash
ros2 launch autoware_meteor meteor.launch.xml model_path:=$PWD/../../models/meteor2
```

v157: pass a `param_path` with `engine_path` = the v157 engine, `use_lidar: true`,
`skip_outputs: [lane_logit, depth]`; its bags (`data/bags/<root>`) carry only `VelocityReport`, so also
`velocity_topic_type: velocity_report` and `input.velocity_topic: /vehicle/status/velocity_status`.

| Launch arg | Default | Meaning |
|---|---|---|
| `model_path` | `~/autoware_data/ml_models/meteor` | directory holding the engine named in `engine_path` |
| `param_path` | `config/meteor.param.yaml` | node parameters |
| `topics_param_path` | `config/meteor_topics.param.yaml` | input topic names |
| `output/objects` | `/perception/object_recognition/detection/meteor/objects` | remap of `~/output/objects` |
| `output/ego_trajectory` | `~/output/ego_trajectory` | remap |
| `output/control_cmd` | `~/output/control_cmd` | remap |
| `output/twist_cmd` | `~/output/twist_cmd` | remap |
| `use_container` / `container_name` | `false` / `meteor_container` | load into an existing component container |
| `log_level` | `info` | |

## Upgrading from METEOR v157 (2026-12-03)

The node keys on the engine's tensors, so one build runs both models. What changed for METEOR2:

| Area | METEOR v157 | METEOR2 (Gather form, v1.0) |
|---|---|---|
| Engine | `meteor_v157c3Z[_lidar]_fp16.engine` | `meteor2_gather_mixed.engine` (`meteor_infer --mixed`; plain fp16 is wrong, see Engine) |
| Image input | 768×432 | 1152×648 (`INTER_CUBIC` up, `INTER_AREA` down); `K` scaled to the engine size |
| Ego input | `v0` | `v0`, `acc` (causal, 0.4 s), `ego_hist` (8 × (speed, accel, yaw rate, curvature) at t − 0.5 k s), `route` (defaults to zeros) |
| Velocity topic | `VelocityReport` | `Odometry` `/localization/kinematic_state` (default; pose-based history, as in training) or `VelocityReport` (history dead-reckoned from `heading_rate`) |
| LiDAR | optional (`lidar_bev`) | none (`use_lidar: false`) |
| 3D boxes | 3×3 peaks, yaw = atan2 | 5×5 peaks, yaw = ½ atan2 (box axis): `orientation_availability` SIGN_UNKNOWN |
| Lane / seg2d / depth | argmax / `depth_mean` in the graph | `lane_logit`, `seg2d_logit`, `depth_logit`: argmax / expected depth on the CPU |
| 2D detection | 3 scales (`hm2d_s0..2`) | 1 scale (`hm2d`, stride 4) |
| Occupancy | `occ` | `occ_logit` (same layout) |
| Ego trajectory | 7 points, 0…3 s | 13 points, 0…6 s (`ego_path_6s`) |
| Image topics | seg 108×192, depth 54×96 | seg and depth 162×288 |
| `skip_outputs` | `[lane_logit, depth]` | `[depth]` |

Runtime (`deploy/cpp`): `MeteorRT` copies the METEOR2 output names and takes extra f32 inputs with
`setInput(name, ptr, n)` (zero if never set); `meteor_infer` gained `--fp32` and `--mixed`.
Test data: METEOR2 input bags `data/bags_meteor2/<root>` (+ `Odometry`, + `heading_rate`; the synthesized
cloud is in the bags for visualization only: METEOR2 does not use it, `use_lidar: false`).

## Inputs

Topic names come from `config/meteor_topics.param.yaml`, not from remaps. The list index is the engine
camera slot; both lists must have exactly N entries (N = engine `imgs` dim 1, 8 for both models), else the
node refuses to start.

| Parameter | Default topic | Type |
|---|---|---|
| `input.image_topics[i]` | `/sensing/camera/camera{i}/image_rect_color` | `sensor_msgs/Image` (via `image_transport`) |
| `input.camera_info_topics[i]` | `/sensing/camera/camera{i}/camera_info` | `sensor_msgs/CameraInfo` |
| `input.velocity_topic` | `/localization/kinematic_state` | `nav_msgs/Odometry` or `autoware_vehicle_msgs/VelocityReport` (`velocity_topic_type`) |
| `input.pointcloud_topic` | `/sensing/lidar/concatenated/pointcloud` | `sensor_msgs/PointCloud2` (only if `use_lidar` and the engine has `lidar_bev`) |
| TF | `base_link` → each `CameraInfo.header.frame_id`, and → the cloud frame | `/tf`, `/tf_static` |

Camera slot order (fixed by training): 0 `CAM_FRONT_WIDE`, 1 `CAM_FRONT_LEFT`, 2 `CAM_FRONT_RIGHT`,
3 `CAM_BACK_WIDE`, 4 `CAM_BACK_LEFT`, 5 `CAM_BACK_RIGHT`, 6 `CAM_FRONT_NARROW`, 7 `CAM_BACK_NARROW`.

### Supported input formats

- **Images**: any encoding `cv_bridge` converts to `rgb8` (`rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`, ...).
  Transport `raw` or `compressed` (`image_transport` parameter). Images must be rectified. Any size:
  resized to the engine input (METEOR2 1152×648, v157 768×432) with `INTER_AREA` when shrinking, else
  `INTER_CUBIC` (as the training loader); `K` is scaled to match (from `CameraInfo.p` if set, else `k`).
- **Calibration**: `T_cam_ego` = TF `lookupTransform(camera_frame, base_link)`, looked up once per camera.
- **Ego speed**: `Odometry.twist.twist.linear.x` or `VelocityReport.longitudinal_velocity`, m/s; must be
  newer than `max_velocity_age`, else the frame is skipped.
- **Ego-motion history** (METEOR2 inputs `ego_hist`, `acc`): every message of the velocity topic is kept
  for 5 s. `ego_hist` = 8 rows of 0.5 s, newest first, (speed / 10, accel / 3, yaw rate / 0.5,
  curvature / 0.1) from the poses at t − 0.5 k (`bevlane/dataset.py` `rmap_inputs`); `acc` = (v(t) −
  v(t − 0.4 s)) / 0.4 s (`causal_acc`). With `Odometry` the poses are `pose.pose`; with `VelocityReport`
  they are dead-reckoned from `longitudinal_velocity` and `heading_rate` (an approximation: on valday
  accel −0.09 m/s², 6 s path ≤ 0.35 m vs the pose-based history). Rows without history are
  zero (the first 4.5 s after start, or after a gap > 0.5 s / time going back).
- **Route** (METEOR2 only). Setting `input.route_topic` enables a latched centerline in the map frame.
  Each image set uses the camera timestamp to look up the ego pose. The node projects the pose
  onto the centerline, samples six distances along it, and divides the ego-frame coordinates by ten.
  Beyond the end, the centerline continues along its last direction, following the training convention.
  An absent or empty route gives thirteen zeros.
- **Point cloud**: any `PointCloud2` with float32 `x`, `y`, `z` fields (other fields ignored), in any
  frame with a TF to `base_link`. One sweep. Rasterised on the CPU into 400×250 cells of 0.4 m (±80 m
  ahead/behind, ±50 m lateral), z clipped to [−1, 4] m: log1p(count), max z, mean z, occupancy. The cloud
  is used if its stamp is within `max_lidar_time_diff` of the camera set; otherwise the node runs
  camera-only.
- **Default sync**: inference is triggered by camera `anchor_camera_id` (pick the camera that arrives last).
  The set is rejected if the camera stamps span more than `max_camera_time_diff`. One frame is
  pending at most; older ones are dropped (`~/debug/dropped_frames`).
- **Exact sync for native evaluation** (`native_ego_history: true`) requires
  `trigger_on_synchronized_cameras: true`, `ego_mode_hysteresis: 0.0` and odometry
  with parent frame `map` and child frame `base_frame`. Send all images, a
  CameraInfo per slot and odometry at identical nanosecond stamps. A bounded
  FIFO holds four exposures and preserves complete sets during callback skew.
  Route projection uses that exposure's odometry pose. The worker publishes
  each raw prediction and sends a copy to the routed topic only after 4.5 s
  of causal history and a valid navigation input. Read the `native_io` JSON
  log for timestamps, queue depth, losses, input tensors and readiness.
  The native gate does not modify any candidate.
  For an integrated Pilot.Auto recording, run
  `python3 scripts/audit_native_history.py <recording>`. In exact-sync logs,
  `passed` requires one observed candidate for each `routed_ready` stamp and none
  outside that set. A missing candidate is a coverage failure, not a diagnosis
  of the planner or a reason to bypass a safety stop. `history_passed` reports
  the input-history check separately. Logs predating the readiness flag
  retain their historical checks.

  Optional for new native simulation recordings: set ROS parameter
  `native_history_clock_receipt: true` (default false), then run
  `python3 scripts/audit_native_history.py <recording> --require-history-clock`.
  The node adds `history_clock` to each `native_io` entry: count, first/last and
  span in integer ns, and min/max consecutive gaps (both zero for one sample).
  These summarize the retained samples through exposure, not the latest arrival,
  pre-reset gaps, missing observations, or a physical shutter. No policy changes.
  The strict audit compares the summary against the contiguous logged tick suffix
  projected by `int(sim * 1e9)`; it requires monotone resolvable simulation seconds,
  no retained gap over 500 ms, and checks the existing 4.5 s minus 1 µs readiness
  convention in integer ns. Supply a single native consumer session: the retained
  start cannot move backwards. Duplicate JSON keys in native entries and tick
  records are rejected. This cannot authenticate the publisher, prove every
  retained stamp from extrema, or recover precision lost by the tick writer.
  The default audit remains compatible with older logs: it uses rounded
  `span_s` (nine significant digits, ambiguous near readiness) and does not
  independently bind internal gaps. Do not use it as an exact clock witness.

### Optional rectified Gather benchmark

For a separate benchmark profile, copy the topics YAML into the run directory.
Keep its topic arrays and add these ROS parameters under `ros__parameters`.
Use the fixed slot order above and an independently verified rig manifest.
Record the manifest, effective parameters, model and executable hashes with the run.

| Parameter | Required value |
|---|---|
| `strict_gather_camera_contract` | `true` to enable validation. The default is `false`. |
| `native_ego_history`, `trigger_on_synchronized_cameras` | Both `true` |
| `ego_mode_hysteresis`, `image_transport`, `base_frame` | `0.0`, `raw`, `base_link` respectively |
| `input.gather_frame_ids` | Eight distinct optical frame names, one per slot |
| `input.gather_intrinsics` | 32 doubles. Append `[fx, fy, cx, cy]` in 1600 × 900 pixel coordinates for each slot. |
| `input.gather_extrinsics` | 96 doubles. Append the top three rows of each rigid `T_cam_ego` in row-major order. For a camera pose `(R, t)` in base_link use `[Rᵀ, −Rᵀt]`, with translation in metres. |

The receiver requires distinct resolved topics and camera poses. Each exposure
must have a positive increasing stamp matching odometry and every camera pair.
Malformed wire timestamps are rejected before ROS time conversion. A duplicate
in a pending camera group invalidates the group. A message received after its
group was consumed counts as late and invalidates a complete-delivery claim.
Images are tightly packed 1600 × 900 RGB8. CameraInfo must match the exact
pinhole K, projection [K | 0], identity R, five zero plumb_bob coefficients,
no ROI and no downsampling. The receiver uses the transform at the exposure
and requires an identical, zero-stamped latest transform. This tests consistency
with static TF. Verify publisher identity and the static channel separately.
The first transform allows 1e-6 absolute error per rotation or translation
entry for float conversion. Subsequent transforms must also equal the cached
float matrix. Invalid configuration stops startup. A sample mismatch rejects
that exposure before inference and logs `native_drop` with the reason.

The existing resize and model bindings still produce 1152 × 648 RGB input.
Check all loss counters, capture cadence (11 Hz), delivered pixels and physical
calibration independently. This guard cannot identify spoofed metadata or a
wrong manifest. Keep strict-profile results separate from historical runs.

## Outputs

All under the node namespace (`/meteor/...` with the default launch). BEV outputs are in `base_link`
(x forward, y left), per-camera outputs in the camera frame. The native evaluation publishes the raw trajectory on every inference. Optional heads are computed only while subscribed.

| Topic | Type | Content |
|---|---|---|
| `~/output/objects` | `autoware_perception_msgs/DetectedObjects` | 3D boxes, CAR (vehicle) / PEDESTRIAN (VRU), height from `box_height`; stationary → `has_twist` with zero twist; METEOR2: `orientation_availability` SIGN_UNKNOWN (yaw = box axis) |
| `~/output/predicted_objects` | `autoware_perception_msgs/PredictedObjects` | same boxes + 3 predicted paths (6 waypoints, 0.5 s step) with mode confidences; random UUIDs (not tracked) |
| `~/output/unknown_objects` | `autoware_perception_msgs/DetectedObjects` | 2D "obstacle" boxes lifted to BEV with predicted depth, label UNKNOWN |
| `~/output/routed_ego_trajectory` | `autoware_planning_msgs/Trajectory` | Native evaluation only. A copy of the raw prediction when the full history and navigation inputs are present. |
| `~/output/ego_trajectory` | `autoware_planning_msgs/Trajectory` | selected ego plan, 0.5 s step: METEOR2 13 points (0…6 s, `ego_path_6s`), v157 7 points (0…3 s) |
| `~/output/ego_command` | `autoware_internal_debug_msgs/Float32MultiArrayStamped` | `[steer_rad, accel_mps2, brake_prob, mode, p_mode0, p_mode1, p_mode2]` (names in `layout.dim[0].label`) |
| `~/output/control_cmd` | `autoware_control_msgs/Control` | same command for Autoware control: `lateral.steering_tire_angle` = steer (rad, left +), `longitudinal.acceleration` = accel (m/s², negative = braking), `longitudinal.velocity` = mean speed of the selected plan over its first 0.5 s; rotation rate / jerk undefined. Brake probability only on `ego_command` |
| `~/output/twist_cmd` | `geometry_msgs/Twist` (unstamped) | `linear.x` = same velocity as `control_cmd`, `angular.z` = velocity × curvature of the arc from the origin (tangent to +x) through the plan's first waypoint, `2y/(x²+y²)` (rad/s, no wheelbase needed) |
| `~/output/traffic_light` | `tier4_perception_msgs/TrafficLightArray` | ego-relevant light: one CAR light, `traffic_light_id` 0 (no map id), one CIRCLE / SOLID_ON element, color GREEN / AMBER / RED, confidence = softmax prob; empty `signals` when the network says "no light" |
| `~/output/lane_map` | `nav_msgs/OccupancyGrid` | BEV class id per 0.2 m cell (800×500, origin (−80, −50)): 0 background, 1 road, 2 sidewalk, 3 crosswalk, 4 laneline, 5 stopline, 6 road_edge, 7 marking, 8 parking |
| `~/output/risk_map` | `nav_msgs/OccupancyGrid` | area risk 0..100 (sigmoid × 100), 0.2 m cells (400×250, origin (−40, −25)) as in [the training target](../../../bevlane/risk_field.py) |
| `~/output/occupancy` | `sensor_msgs/PointCloud2` | occupied voxel centres: `x, y, z, confidence` (float32), `label` (uint8, class 1..9); 0.4 m voxels, ±40 m, z −1…5.4 m |
| `~/output/camera{i}/objects` | `tier4_perception_msgs/DetectedObjectsWithFeature` | 2D boxes (ROI in `CameraInfo` pixels); car/truck/bus/bicycle/motorcycle/pedestrian mapped, other classes UNKNOWN, road_paint hidden |
| `~/output/camera{i}/seg_mask` | `sensor_msgs/Image` mono8, METEOR2 162×288 (v157 108×192) | 21-class image segmentation (argmax; METEOR2: argmax of `seg2d_logit` on the CPU) |
| `~/output/camera{i}/depth` | `sensor_msgs/Image` 32FC1, METEOR2 162×288 (v157 54×96) | expected depth, metres (METEOR2: softmax of `depth_logit` × 64 log bins over 1.5–90 m, on the CPU) |
| `~/debug/processing_time_ms` | `autoware_internal_debug_msgs/Float64Stamped` | preprocess + inference + publish |
| `~/debug/pipeline_latency_ms` | same | now − camera stamp |
| `~/debug/dropped_frames` | same | camera sets dropped so far |
| `~/debug/stage_time_ms` | `Float32MultiArrayStamped` | `[preprocess, infer, publish, total]` (infer = wall time of `MeteorRT::infer`: H2D + engine + D2H) |
| `~/debug/ego_modes` | `Float32MultiArrayStamped` | METEOR2 probabilities for the three modes followed by their ego-frame (x, y) waypoints in metres, flattened in mode and time order (3 × 12 × 2) |

## Parameters

`config/meteor.param.yaml` (all required; no defaults in code):

| Name | Default | Meaning |
|---|---|---|
| `engine_path` | `$(var model_path)/meteor2_gather_mixed.engine` | serialized TensorRT engine |
| `plugin_paths` | `[]` | shared libraries loaded before deserialising (e.g. the optional lift plugin) |
| `use_cuda_graph` | `false` | needs an engine built with `--max-aux-streams 0` |
| `gpu_id` | `0` | |
| `image_transport` | `raw` | or `compressed` |
| `anchor_camera_id` | `0` | slot that triggers inference |
| `trigger_on_synchronized_cameras` | `false` | for single-pass replay, schedule when a synchronized camera group and ego speed are available, and use the anchor slot for the trajectory timestamp |
| `reliable_images` | `false` | Request reliable image delivery. Native evaluation retains four messages per slot and requires reliable CameraInfo as well. Legacy mode retains two images per slot. |
| `native_ego_history` | `false` | Require the 32-value METEOR2 ego history and acceleration bindings, exact synchronized odometry, images and CameraInfo with pure argmax. Emit a `native_io` JSON record per inference giving the input history, route, native ego logits, waypoints and selected mode. |
| `input.route_topic` | empty | METEOR2 only. Subscribe to a transient-local `nav_msgs/Path` in `map` and use the camera-time `map` to `base_link` transform to express the 5, 10, 15, 20, 30 and 50 m lookaheads in ego coordinates. An empty path clears the route. |
| `max_camera_time_diff` | `0.05` s | camera set sync tolerance |
| `velocity_topic_type` | `odometry` | or `velocity_report` |
| `max_velocity_age` | `0.5` s | |
| `use_lidar` | `false` | v157 LiDAR engine only; ignored (warning) if the engine has no `lidar_bev` |
| `max_lidar_time_diff` | `0.1` s | |
| `base_frame` | `base_link` | |
| `score_threshold_3d`, `topk_3d` | `0.3`, `64` | 3D box decode (METEOR2: 5×5 peaks, yaw = ½ atan2 (box axis, front / back unresolved); v157: 3×3) |
| `box_nms` | `true` | removes duplicate peaks of one object |
| `box_height` | `[1.6, 1.7]` m | vehicle, VRU (the network predicts no height) |
| `ego_mode_hysteresis` | `0.35` | logit bonus for the previous ego mode |
| `score_threshold_2d`, `topk_2d_per_camera` | `0.3`, `48` | 2D decode and unknown-obstacle lift |
| `hidden_2d_classes` | `[7]` | 2D classes not published (7 = road_paint) |
| `skip_outputs` | `[depth]` | engine outputs not copied off the GPU (their topics stay silent). METEOR2 uses every output; skip `depth_logit` (95.6 MB/frame) or `occ_logit` (25.6 MB) when nobody needs depth / unknown objects or occupancy. v157: `[lane_logit, depth]`, add `occ` to save ~16 ms |

## Performance

RTX 4090 + i9-14900K, TensorRT 10.8, no CUDA graph, bag replay at 5 Hz, all topics subscribed, same node
build (2026-12-04), medians of `debug/stage_time_ms` per scene, range over the 6 scenes (ms; infer = H2D +
engine + D2H):

| Model / engine | preprocess | infer | publish | total | total p95 |
|---|---|---|---|---|---|
| METEOR2, `meteor2_gather_mixed.engine` (`data/bags_meteor2`) | 4.6–7.8 | 31.8–31.9 | 39.8–42.1 | 78.5–81.0 | 83.3–85.8 |
| METEOR v157 camera only, `meteor_v157c3Z_fp16.engine` | 0.3–0.4 | 22.7 | 20.6–23.7 | 43.6–46.7 | 45.0–48.3 |
| METEOR v157 + LiDAR, `meteor_v157c3Z_lidar_fp16.engine` (2026-12-03 bags) | 2.6–10.0 | 23.3 | 19.8–22.6 | 45.9–55.5 | 50.8–59.1 |

METEOR2 costs ~35 ms more than v157 camera only:
- **infer +9 ms**: larger input, fp32 layers of the mixed engine, ~210 MB copied off the GPU per frame
  (v157 ~58 MB); `depth_logit` alone is 95.6 MB.
- **publish +20 ms**: CPU argmax of `lane_logit` / `seg2d_logit` and expected depth over 64 bins (v157 has
  them in the graph).
- **preprocess +6 ms**: the 768×432 test images are upscaled to 1152×648.

Engine alone (`meteor_infer`): fp32 47.2 ms, mixed 31.9 ms, plain fp16 27.1 ms (wrong outputs).

METEOR v157 by stage and by what is subscribed (2026-12-02 build, which still split H2D / engine / D2H; fp16, bag replay at 5 Hz, medians over 6 scenes, ms):

| Setup | preprocess | H2D | inference | D2H | publish | total |
|---|---|---|---|---|---|---|
| camera only, only `objects` + `ego_trajectory` subscribed | 0.8 | 0.55 | 18.9 | 3.3 | 0.5 | 24.0 |
| camera only, all topics | 0.8 | 0.55 | 18.9 | 3.3 | 19.8–23.1 | 43.4–46.6 |
| camera + LiDAR (285k–546k points), all topics | 3.9–9.8 | 0.6 | 19.4 | 3.3 | 20.0–23.0 | 47.6–56.1 |
| camera + LiDAR, only `objects` + `ego_trajectory` (arterial_day) | 10.8 | 0.7 | 19.3 | 3.3 | 0.6 | 34.6 |
| camera + LiDAR, `occ` skipped, rest subscribed (arterial_day) | 10.9 | 0.7 | 19.4 | 1.9 | 6.3 | 39.2 |

The LiDAR raster runs on the CPU (most of the preprocess time); occupancy decode is most of the publish
time.

## Scripts (test fixtures)

Both read a METEOR demo scene `data/<root>/<scene>/` (`manifest.json`, `img/NNNN_<CAM>.jpg` at 768×432,
`ego_motion.npz`, optional `lidar_bev/NNNN.npz`) and publish `camera{i}/image_rect_color` (rgb8), `camera{i}/camera_info`
(frame `meteor_cam{i}`), static TF `base_link → meteor_cam{i}` from the manifest, and
`/vehicle/status/velocity_status`. Installed to `lib/autoware_meteor/`. Need `opencv-python` and `numpy`.
Images stay at the scene resolution (768×432): the node upscales them to 1152×648 for METEOR2, which also
exercises the ROI rescale of the 2D outputs.

### `scene_player.py` (live)

```bash
ros2 run autoware_meteor scene_player.py data/arterial_day/<scene> [--cams 8] [--rate 5] [--start 0] [--hold]
```

Publishes the scene in real time. `--hold` repeats frame `--start` forever (useful for debugging one
frame). Cameras and `VelocityReport` only: **no point cloud, no `Odometry`** (for METEOR2 run it with
`velocity_topic_type: velocity_report`, `input.velocity_topic: /vehicle/status/velocity_status`; its
`heading_rate` is 0, so the history has no yaw rate).

### `scene_to_bag.py` (rosbag2)

```bash
ros2 run autoware_meteor scene_to_bag.py data/arterial_day/<scene> data/bags_meteor2/arterial_day \
  [--no-lidar] [--cams 8] [--rate 5] [--start 0] [--count 0]
ros2 bag play data/bags_meteor2/arterial_day --delay 2
```

Writes an mcap bag with the same topics plus `/localization/kinematic_state` (`nav_msgs/Odometry`
`map → base_link`: scene pose x, y, yaw from `ego_motion.npz`, twist = v0 and yaw rate) and a
`heading_rate` (backward yaw difference) in `VelocityReport`. Without `--no-lidar` it also writes
`/sensing/lidar/concatenated/pointcloud` (`base_link`, ~1.6–2.0 GiB per scene; ~1.1 GiB with `--no-lidar`).
The METEOR2 bags (`data/bags_meteor2/<root>`) keep the cloud for visualization: METEOR2 ignores it. The demo scenes hold no raw LiDAR, only the
4-channel raster, so the cloud is **synthesized** from `lidar_bev/NNNN.npz`: points at cell centres whose
raster equals the stored one. It tests the full node path, but it is not real LiDAR geometry. Bag
timing: all messages of a frame share one header stamp; slot 0 is written last (the default anchor);
the cloud is written 50 ms before the cameras (a 5 MB cloud at the same time made images arrive after
the anchor and frames were dropped).

### Recording outputs with inputs

```bash
ros2 launch autoware_meteor meteor.launch.xml model_path:=$PWD/models/meteor2 &
ros2 bag record -a -s mcap -o data/bags_meteor2/meteor2_arterial_day_all --exclude-regex '^/rosout$|^/parameter_events$' &
ros2 bag play data/bags_meteor2/arterial_day --delay 2
# then stop the recorder and the node with SIGTERM (SIGINT is ignored when backgrounded from a script)
```

`data/bags_meteor2/meteor2_<root>_all` (METEOR2, 6 scenes, re-recorded 2026-12-04 with the cloud, 2.1–2.5 GiB each) and `data/bags/<root>_meteor_all`
(v157 + LiDAR) were made this way.

## Limitations

- Header stamps in the test bags are the conversion time and there is no sim clock, so
  `pipeline_latency_ms` is meaningless on bag replay.
- Objects are not tracked (random UUIDs per frame); `traffic_light` has no map id.
- Whether `base_link` equals the training ego origin is not verified.
- Behaviour of the ego path during the first 4.5 s (partial history) is not characterised by the model card.
- The test bags' `Odometry` is the scene pose at 5 Hz; a real localization runs at a higher rate (handled,
  the history interpolates) but was not tested.
- Not tested: an engine with N ≠ 8 cameras, `compressed` transport, real (non-synthesized) LiDAR, INT8 / Orin.


### Single-exposure Gather receipt

For a controlled offline replay in strict Gather mode, set
`gather_receipt_stamp_ns` to the exact positive camera header timestamp in
nanoseconds. The default (0) does not fingerprint or log any images. At that
stamp only, after a successful inference/publish, `gather_receipt` logs the
dimensions, exact input frame identities, per-slot FNV-1a-64 hex fingerprints of the packed planar RGB8
bytes supplied to inference, and the corresponding model-space K and
camera-from-ego matrices (row-major). It never writes images or changes model
inputs, camera synchronization or trajectory selection. The extra CPU work
is diagnostic only; do not enable it in throughput or latency scoring.
Receipts contain camera calibration and frame identities: keep the logs in
the isolated offline replay environment. Do not publish or attach them.

Use independently matched exposure/pose plus pinned model and preprocessing
when comparing receipts. Equal fingerprints are a practical byte-consistency
check, not a cryptographic proof; differing fingerprints do not quantify the
realism gap. An absent receipt is not a matching result.

Compare receipts from independently matched exposures (their timestamps need
not be equal across clocks):

```bash
python3 scripts/compare_gather_receipts.py reference.log candidate.log \
  --left-stamp-ns 10123456 --right-stamp-ns 30123456
```

The JSON shows eight per-slot fingerprint comparisons and max absolute K/T
differences and reports the model-slot name and recorded frame identity.
It refuses different frame-to-slot bindings rather than assuming aliases.
Exit status is 0 for matching receipts, 1 for differing receipts
and 2 for missing, ambiguous or malformed selected records. Other model
inputs are not compared here; pair by independent evidence and use the same
frozen engine. Neither matching nor differing receipts establish model
accuracy or that the gap got smaller.
