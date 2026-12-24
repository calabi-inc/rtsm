# Configuration

RTSM ships its defaults in `rtsm/cfg/rtsm.yaml` and uses
`rtsm/cfg/demo_config.yaml` for `rtsm demo`. A source checkout may also have a
`config/` symlink. You can tune a small override file without editing the package.

## Start with the symptom

These commands work with core dependencies, without loading models or a GPU:

From a source checkout, `python -m rtsm config ...` uses the checkout directly
without requiring an updated console-script installation.

```bash
rtsm config explain --symptom pollution
rtsm config explain --symptom duplicates
rtsm config explain --demo --symptom missing
```

The guide shows the active backend's controls and their tradeoffs, and flags
settings that currently have no effect. Choose from `missing`, `duplicates`,
`pollution`, `latency`, and `search`, or omit `--symptom` for the full guide.

Older configuration files may still carry keys the pipeline never read:
`masks`, `staging.min_area_px`, `filters.depth.valid_min_pct`,
`filters.aspect_ratio`, `filters.solidity_min`, `filters.border_touch_max_pct`,
and the `filters.border` subsection. They are reported as advisories. The live
mask-area cutoff is `filters.min_area_px` and the live depth rejection
fraction is `staging.depth_valid_min`. Coverage and border contact are scored
softly through the `staging.w_*` weights rather than rejected outright.

The shipped configuration uses the general indoor vocabulary (`vocab: null`,
48 classes) with `box_threshold 0.20`. Site- or task-specific tuning does
**not** go into the packaged file: keep it in a sparse profile that layers
only the keys it changes. The RC-car reference experiment, for instance,
ran a five-object vocabulary with `box_threshold 0.30` and the opt-in
receive-time clearance from a three-key profile:

```yaml
# my-site.profile.yaml
segmentation:
  grounded_sam2:
    box_threshold: 0.30
    vocab: [teddy bear, water bottle, scissors, tissue box, dumbbell]
io:
  clearance:
    enable: true
```

```bash
python -m rtsm --profile my-site.profile.yaml
rtsm config show --profile my-site.profile.yaml
```

Inspect any vocabulary before evaluating on a different scene. The demo has a
different vocabulary and confirmation policy. None of these is a universal
reliability preset.

## Repeatable tuning

Save just the values you want to investigate in a file such as `room.yaml`:

```yaml
# An experiment, not a calibrated recommendation.
staging:
  depth_valid_min: 0.10
```

Then inspect, validate and replay the same profile:

```bash
rtsm config explain --profile room.yaml --symptom pollution
rtsm config validate --profile room.yaml
rtsm --replay recordings/my-room --profile room.yaml
rtsm demo --profile room.yaml
```

Precedence is **base configuration → profiles in order → `--set` values in
order**. Nested mappings merge; lists replace. Omitted settings retain their
base values. Use `--profile` for a small patch; `--config` selects a complete
base file. Both runners support these flags. The main runner is headless by
default (`visualization.enable: false` since P1 task 7): `python -m rtsm --viz`
starts the 3D dashboard and opens the browser, `--no-viz` forces it off (headless
replay, eval, CI). `rtsm demo` keeps the dashboard on and accepts `--no-viz`. The
demo's `--port` and `--no-viz`, and the main runner's `--viz` / `--no-viz`, take
precedence over configuration values.

Restart to apply a profile. There is no live-update API yet: component
constructors cache some values. Change one suspected cause, compare against the
same replay, and inspect wrong identities, misses, position error and stage
latency. More confirmed objects alone does not establish better quality.

---

## Minimal setup profile

For example, use the following as a `--profile` layered over the packaged
defaults. Incoming per-frame intrinsics take precedence in the pipeline:

```yaml
camera:
  width: 640
  height: 480
  fx: 604.6
  fy: 604.9
  cx: 318.8
  cy: 259.2

segmentation:
  backend: grounded_sam2   # Apache-2.0 default

io:
  receiver: websocket      # or zeromq for RealSense + RTABMap
```

---

## Camera Intrinsics

Match these to your RGB-D camera. Values below are for RealSense D435i:

```yaml
camera:
  model: D435i
  width: 640
  height: 480
  aligned_to: color
  fx: 604.634705
  fy: 604.906738
  cx: 318.806030
  cy: 259.239777
```

---

## Segmentation Backend

The segmentation backend determines which models extract object masks from each frame. This is the most impactful setting for both performance and licensing.

```yaml
segmentation:
  backend: grounded_sam2    # default (Apache-2.0)
  weights_policy: warn      # warn | strict | off: FastSAM / YOLOE files checked by sha256 against the validated files
  retina_masks: false       # false = 640x640 (fast), true = original resolution
  warmup_inference: true    # every model runs its first inference at start-up, on synthetic input
```

| Backend | Description | License | Mean Latency |
|---------|-------------|---------|-------------|
| `grounded_sam2` | Grounding DINO + SAM2 (text-prompted) | Apache-2.0 | 365 ms |
| `sam2` | SAM2 auto-mask (class-agnostic, no labels) | Apache-2.0 | 1 443 ms |
| `dual` | FastSAM + YOLOE IoU merge (prompt-free, 4 585 built-in categories) | AGPL-3.0 | 126 ms |
| `fastsam` | FastSAM only (class-agnostic) | AGPL-3.0 | 68 ms |
| `yoloe` | YOLOE only (open-vocab, prompt-free) | AGPL-3.0 | 72 ms |

*Mean pipeline latency per processed frame on an RTX 5090, a 1920x1440 iPhone recording replayed at its own rate ([Benchmarks](../benchmarks.md)). `sam2` does not hold that recording's rate; the other four do.*

!!! note "AGPL backends require `ultralytics`"
    Backends using FastSAM or YOLOE require the `ultralytics` package (AGPL-3.0). Install with: `pip install "rtsm[gpu-ultralytics]"`

!!! note "Validated weight files"
    FastSAM and YOLOE weight files are checked by sha256 against `rtsm/models/weights.py` when a backend is created, because the file ultralytics serves under a given name changes upstream. `weights_policy: warn` (default) logs a warning for a missing or different file, `strict` refuses to start, `off` is silent. The eval report header and `resolved.json` record each file's status. See [Installation, Model Weights](installation.md#model-weights).

!!! note "Warm-up at start-up"
    Loading a model's weights is not its first inference. The first call also builds the library's inference backend and starts CUDA and cuDNN, which takes about a second on a workstation GPU and 15 to 35 s on a Jetson Orin Nano. With `warmup_inference: true` (default) that happens when the models are loaded: one synthetic frame goes through the segmenter twice and two batches of noise crops through the image tower and the vocabulary classifier, and nothing of it reaches the memory or a ledger. Start-up takes that much longer and the first frame of a session is an ordinary frame; a live source no longer loses the frames that arrive during it. `false` leaves the start-up on the first frame, as before. A warm-up that fails is logged and left to the first frame. See [Benchmarks, edge](../benchmarks.md#edge-jetson-orin-nano-super).

!!! note "Labels under a prompt-free detector"
    The packaged YOLOE weights are prompt-free: they name objects from their own 4 585 built-in categories (a tag list that includes abstract words such as "heat" or "adaptation"), not from your vocabulary. By default the model's own class name leads an object's labels (`segmentation.labels.prompt_free_primary: detector`); with the known-good weights that reads `bottle`, `cup`, `keyboard`, `file cabinet`. Set `prompt_free_primary: classifier` to keep that name out of the scored labels and let the CLIP vocabulary classifier (`rtsm/cfg/clip/vocab.yaml`) decide: the mitigation when the weights in use label badly, as the `yoloe-26s-seg-pf.pt` that ultralytics 8.4.31 downloads from its v8.4.0 assets does (it named shelves `heat` and boxes `razor blade`). Either way the detector's own name is kept on each observation as `detector_label` in the ledger, and the report header lists each model file's sha256. Under `grounded_sam2` the grounded phrase is the primary label.

### Backend-Specific Settings

Each backend has its own configuration block:

```yaml
segmentation:
  # Grounding DINO + SAM2 (default)
  grounded_sam2:
    gdino_model_id: IDEA-Research/grounding-dino-tiny
    sam2_model_id: null          # null = use sam2.model_id
    device: cuda
    box_threshold: 0.25          # detection confidence
    text_threshold: 0.2          # text matching threshold
    vocab: null                  # null = default 30-class indoor vocab

  # SAM2 auto-mask
  sam2:
    model_id: facebook/sam2.1-hiera-small
    device: cuda
    points_per_side: 32
    pred_iou_thresh: 0.7
    stability_score_thresh: 0.92

  # FastSAM (AGPL)
  fastsam:
    model_path: model_store/fastsam/FastSAM-x.pt
    device: cuda
    imgsz: 640
    conf: 0.6
    iou: 0.7

  # YOLOE (AGPL)
  yoloe:
    model_path: model_store/yolo/yoloe-26s-seg-pf.pt
    device: cuda
    imgsz: 640
    conf: 0.25
    iou: 0.5

  # Dual-confirmation settings (backend: dual)
  dual:
    iou_confirm_threshold: 0.40     # IoU for cross-validation
    priority_boost_dual: 0.3        # priority boost for dual-confirmed masks
    prefer_mask: yoloe26            # which mask to keep for dual-confirmed
```

---

## I/O & Receiver

RTSM ships three live receiver backends (`websocket`, `zeromq`, `ros2`) and the offline `bag` source, all transport adapters on the one ingest front-end (a plug-in can register a third under the `rtsm.sources` entry-point group; see the [Ingest Sources guide](../guides/ingest-sources.md)), plus the **bag source** for recorded data (`rtsm --bag PATH`; ROS 1 bags, rosbag2, MCAP — see [Reading Bags](../guides/bags.md)):

```yaml
io:
  receiver: websocket               # websocket | zeromq | ros2 | bag
```

### WebSocket Receiver (Calabi Lens / ARKit)

```yaml
io:
  receiver: websocket
  websocket:
    host: "0.0.0.0"
    port: 8765
    require_tracking_normal: true    # drop frames with bad tracking
    confidence_threshold: 2          # 0=all, 1=medium+high, 2=high only
```

The keyframe cadence and the non-keyframe throttle live under `ingest:`
(`keyframe_every_n`, `nonkf_min_interval_s`); see [Ingest Clock & Admission
Timing](#ingest-clock-admission-timing). Their former paths
`io.websocket.keyframe_every_n` / `io.websocket.nonkf_min_interval_s` still
work in a config file, a profile or `--set` with a deprecation warning until
0.4.0 (see "Deprecated paths" below).

### Receive-Time Forward Clearance (opt-in)

```yaml
io:
  clearance:
    enable: false                    # default off: no per-frame cost, no /stats field
```

When enabled (websocket receiver only), every frame that passes the tracking
filter and the non-keyframe throttle gets a 10th-percentile depth statistic
over the central image band right after depth decode -- on the receiver
thread, before the ingest queue and any GPU work -- published as
`/stats.forward_clearance = {clearance_m, valid_frac, timestamp}` (`null`
until the first depth frame; `clearance_m == 0.0` means blocked or
unmeasurable, fail-closed). The RC-car reference agent (its own repository)
requires it (`python -m rtsm --set io.clearance.enable=true`, or a profile
with `io.clearance.enable: true`; its preflight refuses to start without the field). With the default `false`
the receiver and `/stats` are identical to a build without the feature.

### ZeroMQ Receiver (RealSense + RTABMap)

```yaml
io:
  receiver: zeromq
  camera_endpoint: tcp://172.27.240.1:5555   # D435i RGB-D frames
  rtabmap_endpoint: tcp://127.0.0.1:6000     # RTABMap pose topics
  apply_map_correction: true                 # compose the bridge's rtabmap.map_correction (map->odom) onto tracking poses
```

The subscriber pairs each RTABMap pose with the nearest camera frame (30 ms slop) from a window of **encoded** JPEG/PNG frames — `ingest.pair_window_s` (2 s) or at most `ceil(pair_window_s × pair_window_fps × 1.5)` frames (90 at the defaults, ≈ 30 MB worst case; `pair_window_fps` is read by nothing else) — and decodes a frame only once its pose has been admitted to the ingest queue. Its non-keyframe throttle reads `ingest.nonkf_min_interval_s` like the other receivers (it was a fixed 0.5 s before). The window has to outlast the latency of a keyframe pose stamp behind the newest camera frame (RTABMap can trail by more than a second during loop closure); an unpaired keyframe is dropped as `no_camera_frame`, not retried.

### ROS 2 Receiver (live graph)

```yaml
io:
  receiver: ros2                    # or: python -m rtsm --ros2
  ros2:
    node_name: rtsm
    qos: auto                       # auto | reliable | best_effort
    discovery_timeout_s: 10.0
    ready_timeout_s: 10.0
    pair_tolerance_s: 0.02
    tf_extrapolation_s: 0.05
    tf_wait_s: 0.5
    world_frame: null
    camera_frame: null
    assume_aligned: false
    session_id: null
    topics:                         # role -> topic; null = discovered by the bag reader's rules
      rgb: null
      depth: null
      rgb_info: null
      depth_info: null
      confidence: null
      tf: null
      tf_static: null
      odom: null
      tracking: null
      seq: null
    publish:                        # RTSM's objects on ROS 2 topics; off by default (see the API page)
      enable: false
      objects_topic: /rtsm/objects  # vision_msgs/Detection3DArray
      markers_topic: /rtsm/markers  # visualization_msgs/MarkerArray; empty = off
      frame_id: auto                # the ros2 source's world frame, else map
      rate_hz: 5.0
      confirmed_only: true
      qos: reliable                 # reliable | best_effort
      latched: true                 # transient-local, depth 1
      marker_size_m: 0.15
      max_hypotheses: 5
```

| key | meaning |
|---|---|
| `node_name` | the rclpy node name (`rtsm`) |
| `qos` | subscription reliability: `auto` follows the publishers (reliable when any publisher is reliable, else best effort); `reliable` / `best_effort` force it; `tf_static` is always transient-local |
| `discovery_timeout_s` | how long to wait for RGB, depth and CameraInfo topics to be advertised before refusing |
| `ready_timeout_s` | then how long to wait for a CameraInfo message and a moving TF chain to the camera frame |
| `pair_tolerance_s` | RGB-depth nearest-stamp pairing window |
| `tf_extrapolation_s` | a TF hop clamps to its nearest sample up to this far outside them |
| `tf_wait_s` | a paired frame waits this long for its TF (newer frames wait behind it) before counting as `pose_missing` |
| `world_frame`, `camera_frame` | override the TF root / the camera frame (defaults: the root that reaches the camera, preferring `map`, `world`, `odom`; the RGB CameraInfo `frame_id`) |
| `assume_aligned` | accept depth whose K differs from the RGB K (only if it is registered to the RGB) |
| `session_id` | the session id written to the ledgers (default `ros2-<start time>`) |
| `topics.<role>` | role overrides; a role naming a topic that is not advertised refuses with `no_<role>_topic` |

Live runs use `ingest.policy: latest` (the default) or `legacy`; `lossless` is replay-only. `rtsm ros2 probe` shows what these settings resolve to on the running graph before any model loads. Environment, QoS and threading notes: the [Ingest Sources guide](../guides/ingest-sources.md#ros-2-live).

### Unit Conversion

If your depth source uses millimeters (e.g., RealSense D435i):

```yaml
units:
  depth_m_per_unit: 0.001     # mm → meters
  pose_m_per_unit: 1.0        # RTABMap poses are already in meters
```

---

### Robot pose mailbox (diagnostic threshold)

```yaml
robot_pose:
  stale_after_s: 0.5    # /stats.robot_pose.stale = age_s > this; diagnostic only; finite, > 0
```

`/stats.robot_pose` (also embedded in every search response) is a latest-value
mailbox written at receive time by the receiver for every tracking-normal
frame; the pipeline does not write it. `age_s` is measured on the server's own
clock since the last accepted write, and `stale` flags `age_s > stale_after_s`.
The flag is **diagnostic**: RTSM never acts on it, and an agent must keep its
own freshness bound (the RC-car agent's `stale_abort_s`). The default 0.5 s is
2.5 nominal periods of a 5 Hz phone stream (session1's receive gaps: p99
0.27 s, max 0.35 s, so 0.3 would flicker on ordinary WiFi jitter) and flips within half a
second of the stream stopping; under replay it is true by definition once the
recording ends. A stamp that goes backwards within one session is accepted
and counted (`sensor_ts_regressions`), never used to freeze the pose; a bad
value for `stale_after_s` is a startup config error.

## Ingest Clock & Admission Timing

Frame admission and memory timing (the receiver's non-keyframe throttle, the
ingest gate's grace / TTL / parallax ages, proto-object expiry and vector-store
upsert scheduling) all read one clock:

- `wall` — process time. Decisions follow real elapsed seconds. The live default.
- `sensor` — the frames' own timestamps, advanced per dequeued frame. A replay
  admits the same frames and builds the same memory at any `--replay-speed`,
  which is what evaluation and A/A regression gates need.
- `auto` (packaged default) — `sensor` under `--replay` and `rtsm demo`, `wall`
  for live receivers.

`rtsm --replay recordings/session1 --set ingest.clock=wall` reproduces the
old wall-clock behaviour; latency analytics, the watchdog, recorder/replayer
pacing and vector-flush cadence always stay on wall time. Object `created_mono`
/ `last_seen_mono` fields in `/objects` are stamped on this clock.

### Ingest policy (how frames wait for the pipeline)

`ingest.policy` selects the queue between the receiver and the pipeline:

- `latest` — per-lane admission. Keyframes go to a small FIFO
  (`keyframe_lane_depth`, default 3) that the pipeline drains first; on overflow
  the **oldest** waiting keyframe is dropped (`keyframe_lane_overflow:
  drop_oldest`), or with `reject` a SLAM-flagged keyframe is refused before it
  is decoded. Non-keyframes have one slot: a newer frame supersedes the waiting
  one, and a non-keyframe older than `max_frame_age_s` (default 2.0 s, `null`
  disables) at dequeue is discarded. Memory stays at a handful of decoded
  frames and the pipeline always sees the freshest input. Supersession is the
  normal steady state when input outpaces the segmenter, not a fault. The
  live default.
- `lossless` — one FIFO of `lossless_depth` (default 32); when it is full the
  producer **waits**, nothing is dropped. Replay and evaluation only: a
  blocking put inside a live receive loop would stall it, so the runner
  refuses `lossless` for live receivers. Under the sensor clock the wait does
  not change what is admitted, so the depth only bounds memory.
- `legacy` — the previous 512-deep tail-drop queue (the config-level
  rollback; it holds up to ~4 GB of decoded frames under congestion).
- `auto` (packaged default) — `lossless` under `--replay` and `rtsm demo`,
  `latest` for live receivers.

`/stats.ingest_lanes` and `/healthz.ingest` (the same snapshot, present in
every mode with no flag) report the policy, per-lane depth, `lane_full` and the
counters (`nonkf_superseded`, `kf_dropped`, `age_dropped`, `blocked_puts`); the
frame-flow trace writes lane-side drops as receiver lines with `source:
"lanes"`. The watchdog reports `backlogged` only when a lane stays full for
three consecutive polls or a frame was discarded for age.

```bash
rtsm config show --profile room.yaml --set object.promote_hits=3 > trial.yaml
rtsm --replay recordings/my-room --config trial.yaml
```

`show` writes valid YAML to stdout and advisories to stderr; a file written in a deprecated layout is printed in the current one (see [Deprecated paths](#deprecated-paths)). Each resolved
configuration has a SHA-256 fingerprint, also printed at runner startup.
Keep the snapshot with the recording and evaluation results. The fingerprint
identifies settings, not model weights, input data or code version.

Profiles and `--set` reject unknown paths to catch typos. They accept settings
from the shipped configurations, documented tuning controls, and any additional
expert settings already declared in your complete `--config` file. Validation
covers the documented tuning controls; it is not a complete schema or a check
of hardware/model compatibility.

```yaml
ingest:
  clock: auto                # auto | wall | sensor (see above)
  dup_window_ns: 200000000   # a non-keyframe within this sensor-time window of the last keyframe is skipped
  non_kf_grace_s: 0.0        # non-keyframe grace right after a keyframe arrives (ingest clock); 0 = off, > 0 enables
  policy: auto               # latest | lossless | legacy | auto (lossless under replay / demo, latest live)
  keyframe_lane_depth: 3     # latest: waiting keyframes kept; overflow drops the oldest
  keyframe_lane_overflow: drop_oldest   # latest: drop_oldest | reject (reject refuses SLAM keyframes before decode)
  max_frame_age_s: 2.0       # latest: non-keyframe older than this at dequeue is discarded (null disables)
  lossless_depth: 32         # lossless: FIFO depth before the replayer waits
  keyframe_every_n: 30       # websocket / replay: every Nth frame is a keyframe (ZeroMQ keyframes come from the SLAM node)
  nonkf_min_interval_s: 0.5  # every receiver: minimum interval between admitted non-keyframes, on the ingest clock
  pair_window_s: 2.0         # ZeroMQ only: how long an encoded camera frame waits for its pose
  pair_window_fps: 30        # ZeroMQ only: with pair_window_s, sizes the window's frame cap (ceil(s × fps × 1.5))
```

`dup_window_ns` was always read by the ingest gate with this default. The
non-keyframe grace is **off by default** (was 0.03): it fired zero times on
session1 under either clock, the dup window covers the same frames under the
sensor clock, and 0.03 sat 3 ms under the 30 Hz frame period. Setting it
above 0 re-enables it (a negative value is rejected at startup, not treated as
off); the one live case it can reach is a non-keyframe dequeued right after a
keyframe that a later stage skipped, which the dup window and the sweep policy
now decide instead.

The keyframe cadence and the throttle are validated at startup with the lane
keys (a bad value exits before any model loads) and the runners read them
from there: the cadence for the websocket and replay receivers, the throttle
for all three (the ZeroMQ throttle was a fixed 0.5 s before). A hand-written demo base that omits them
gets 30 / 0.5, not the demo's 5 / 0.3; the packaged `demo_config.yaml` sets
them explicitly.

### Deprecated paths

| Old path | New path | Removed in |
|----------|----------|------------|
| `io.websocket.keyframe_every_n` | `ingest.keyframe_every_n` | 0.4.0 |
| `io.websocket.nonkf_min_interval_s` | `ingest.nonkf_min_interval_s` | 0.4.0 |

An old path in a full `--config` file, a profile or a `--set` is applied to
the new path before validation and merging (ordinary last-write-wins order),
logged as a WARNING on the `rtsm.cfg` logger and raised as a
`DeprecationWarning`. When one source names both, the new path wins and the
old value is ignored. `rtsm config show` on an old-style file prints the new
layout, and the same settings resolve to the same configuration and
fingerprint whichever path carried them (an `io.websocket` block the move
emptied is dropped). Typos are hinted to the new path, never the old one.
Under `python -W error::DeprecationWarning` an old path is a hard error, as
any deprecation is.

## Frame-Quality Gate

Runs before segmentation on a strided subsample of each frame, so it costs well
under a millisecond and saves a full segmentation pass on unusable frames:

```yaml
gates:
  enable: true
  min_brightness: 5.0            # mean grey level (0-255); below = dark or covered lens
  min_std: 5.0                   # grey standard deviation; below = blank, uniform frame
  min_depth_valid: 0.02          # fraction of finite, positive depth pixels; below = depth failure
  sample_stride: 4               # pixel subsampling for the statistics
```

The defaults are deliberately conservative: they catch black, blank, and
depth-less frames only. Skipped frames are counted as `frame_rejections` in the
latency analytics and summarised in the log at most every ten seconds. Raise the
thresholds only with replay evidence, since a frame-level gate that is too
strict silently starves the map.

---

## Mask Filtering & Heuristics

Hard rejects applied to every mask before scoring:

```yaml
filters:
  min_area_px: 500               # hard reject: minimum mask area in pixels
  depth:
    z_min_m: 0.2                 # depth outside this range counts as invalid
    z_max_m: 8.0
    sigma_max_m: 2.0             # hard reject: max depth spread, p90 minus p10 of the mask's depth (metres)

staging:
  depth_erode_px: 1              # erode mask edges before depth statistics
  depth_valid_min: 0.02          # hard reject: min valid-depth fraction after erosion
  centroid_min_valid: 0.05       # min valid-depth fraction before a 3D centroid is computed
```

Coverage, border contact, and bounding-box size are not hard gates. They enter
the priority score through the `staging.w_*` weights in the next section, so a
wall-sized or edge-touching mask is ranked down rather than dropped.

---

## Staging & Top-K

Controls how masks are prioritized before CLIP encoding:

```yaml
staging:
  topk_preclip: 15               # max masks sent to CLIP per frame
  crop_pad_px: 6                 # padding around mask crops
  clip_input: 224                # CLIP input resolution

  # Priority weights
  w_coverage: 1.0
  w_border_fraction: -1.0
  w_depth_valid: 1.0
  w_depth_spread: 0.0            # 0 = depth spread does not rank a mask down; negative = a penalty per metre (capped at 1 m)
```

Each weight multiplies one property of the mask and the products are summed; a negative weight ranks a mask down. `w_depth_spread` multiplies the mask's depth spread in metres, the quantity `filters.depth.sigma_max_m` limits, capped at 1 m here. It is 0.0: the filter decides which mask is too deep and the ranking does not judge the spread again. Up to release 0.3.1 it was -0.5, which put a mask that passed the filter with a spread near 1 m (a sofa seen along its length, a plant in front of a wall) half a point under a flat patch of floor; `--set staging.w_depth_spread=-0.5` restores that ranking.

---

## Association

Controls how new observations are matched to existing objects:

```yaml
assoc:
  cos_min: 0.90                  # minimum cosine similarity for match
  gate_dist_base_m: 0.50         # 3D distance gate (meters)
  gate_reproj_px: 60             # reprojection distance gate (pixels)
  nearest_m_for_cos: 8           # compare cosine against K nearest by distance
  use_embeddings: true           # use CLIP embeddings for matching
  fallback_all_when_empty: true  # fallback to all WM objects if no nearby ones
```

---

## Object Promotion

Controls when proto-objects become confirmed:

```yaml
object:
  proto_ttl_s: 10.0              # seconds before unconfirmed proto expires
  promote_hits: 2                # observations needed to promote
  stability_promote: 0.55        # minimum stability score
  require_view_bins: 1           # minimum viewpoint directions
  stab_k: 0.45                   # stability update factor
  miss_decay: 0.5                # stability decay on missed frames
```

| Criterion | Config Key | Default |
|-----------|-----------|---------|
| Observation count | `promote_hits` | ≥ 2 |
| Stability score | `stability_promote` | ≥ 0.55 |
| View diversity | `require_view_bins` | ≥ 1 viewpoint |

---

## Sweep Cache & Spatial Grid

Controls the spatial indexing used for efficient neighbor lookups:

```yaml
sweep_cache:
  grid_size_m: 0.25              # cell size (meters)
  per_cell_cap: 64               # max object IDs per cell
  two_d: true                    # drop Z axis for indoor scenes
  yaw_bins: 12                   # 360° / 12 = 30° per bin
  pitch_bins: 5
```

---

## Vector Storage

Configure the embedding store for semantic search:

```yaml
vectors:
  enable: true
  backend: faiss                 # faiss | milvus
  dim: 512                       # CLIP ViT-B/32 embedding size
  faiss:
    index_path: model_store/faiss/index.flatip
  flush_period_s: 3.0
```

---

## API Server

```yaml
api:
  host: "0.0.0.0"
  port: 8002
```

The REST API is available at `http://localhost:8002`. See [REST API Reference](../api/rest-api.md).

---

## MCP (Model Context Protocol)

Enable the embedded MCP server to expose spatial memory to AI agents:

```yaml
mcp:
  enable: true                   # mounts at /mcp/ on the API server
```

When enabled, the MCP SSE endpoint is available at `http://localhost:8002/mcp/sse`. See [REST API — MCP](../api/rest-api.md#mcp-model-context-protocol) for available tools.

---

## Visualization

```yaml
visualization:
  enable: false                  # headless by default; `rtsm --viz` turns the dashboard on
  host: 0.0.0.0
  port: 8083                     # WebSocket port for 3D frontend

  depth:
    min_m: 0.1
    max_m: 3.5                   # max depth for point cloud

  tsdf:
    enable: false                # opt-in: Open3D extraction holds the GIL for seconds (see below)
    voxel_size: 0.01             # 1cm voxels
    sdf_trunc: 0.04              # truncation distance
    max_depth_m: 3.5
    extract_every_n: 30          # extract mesh every N frames

  objects:
    push_interval_ms: 200        # push WM objects to clients
    include_proto: true          # include unconfirmed objects

  analytics:
    push_interval_ms: 1000       # dashboard push cadence (the 1 Hz rollup itself is the analytics ticker's)
    full_sync_interval_s: 30     # full history re-send interval
```

The 3D visualization frontend connects via WebSocket at `ws://localhost:8083/ws`. See [WebSocket API](../api/websocket.md).

**Why both are off by default (2026-09-18).** With the dashboard and TSDF fusion on, the receiver thread ran the
TSDF integration for every keyframe before reading the next frame, and each keyframe also triggered a full
extraction of the fused volume, which holds the Python GIL for 1-2.6 s and grows with the scanned space. In a
whole-process test at the phone's real frame rate that meant `/stats` calls up to 0.62 s (over the 0.6 s bound) and pose gaps up to
0.82 s at every keyframe, and the dashboard client being dropped silently once the cloud exceeded a few MB. The
headless configuration passed every predicate; the dashboard with TSDF off (one cloud per keyframe) passed as
well (the G1-C gate of 2026-09-18; its record is kept with the development notes, outside the repository). Turn the dashboard on for demos and
short sessions (`--viz`); turn TSDF on only for short demos.

---

## Analytics

```yaml
analytics:
  enable: true                   # enable runtime analytics buffers
  retention_s: 3600              # Tier 2 history retention (1 hour)
  buffer_frames: 300             # Tier 1 per-frame ring buffer size
```

When enabled, the **analytics ticker** (one daemon thread per process) rolls the per-frame buffers into per-second buckets at 1 Hz whether or not a visualization client is connected, so headless runs (`--replay`, `rtsm demo --no-viz`, the eval harness) expose the same `GET /stats/analytics` history and real `input_hz` / `effective_ratio` as a run with the dashboard open; the visualization server only forwards the buckets. `/stats/analytics.rollup` reports the ticker's health (`ticks`, `late_ticks`, `stale_rollups`). `analytics.enable: false` disables the buffers and the ticker together (`/stats/analytics` then returns 503).

---

## Sessions

A SLAM boundary (a new session id from the source, a receiver-inferred restart, a `reset` correction, `POST /reset`) freezes the live session instead of discarding it: objects, keyframe clouds, pose history, vectors and crops are kept, listed under `GET /sessions`, persisted and refined by later pose corrections (see [Sessions](../api/rest-api.md#sessions)).

```yaml
sessions:
  enable: true                      # false = the previous behaviour (no freeze; /reset discards)
  dir: sessions                     # frozen sessions on disk; relative to the working directory
  keep_in_memory: 3                 # frozen sessions kept with clouds and vectors in RAM; the rest reload on demand
  cloud_max_points: 150000          # per keyframe at freeze (uniform subsample, seeded by mesh id); 0 = keep all
  persist_crops: true               # the objects' JPEG snapshots into the session folder
  persist_on_freeze: true           # write to disk at freeze (false = memory only)
  boundary_on_clock_rebase: true    # a large backwards sensor jump without an epoch change ends the session
  tracking_gap_s: 2.0               # sensor-time gap between admitted frames that opens a tracking_gap event
  min_keyframes: 1                  # a session ending with fewer keyframes and no objects is discarded, not frozen
  merge_on_link: true               # a correction tying a frozen session to the live map marks it merged
  alias_stamp_tol_ms: 30            # a "ts:<ns>" correction key matches a keyframe within this tolerance
  retention:
    keep_on_disk: 20                # 0 = no cap; the live chain and pinned sessions never count
    max_age_days: 30                # 0 = no age limit
    grace_served_min: 10            # a session served through /sessions/{key} in the last N minutes is never removed
```

A frozen session's folder holds `meta.json`, `objects.json`, `frame_index.json`, `keyframes.json` (poses and the pose history), `clouds.npz`, `vectors.npz`, `crops/<id>/<k>.jpg` and `timeline.jsonl`; a folder is written under a `.tmp` name and renamed, and stray `.tmp` / `.gc` folders are removed at start. Retention runs after start and after every freeze.

---

## SLAM (On-Device)

Settings for handling SLAM-corrected poses from Calabi Lens (on-device RTABMap):

```yaml
slam:
  log_pose_source: true
  accept_pose_corrections: true     # accept loop closure corrections
  correct_working_memory: true      # update WM positions on correction
```

---

## Diagnostics & Ledgers

```yaml
diagnostics:
  enabled: false        # master switch: false = zero overhead, no file
  track_drops: false    # per-dropped-mask detail (reason + box) on the frame line; rtsm eval turns it on
  save_masks: false     # each selected candidate's mask on its obs line as COCO compressed RLE; rtsm eval --save-masks
  event_log_path: null  # null = eval_output/<timestamp>/events.jsonl
  ledgers: false        # P2: pose ledger (one line per sensor frame) in the same file
  ledger_format: jsonl  # jsonl | parquet (converted at close; pip install "rtsm[eval]")
```

One append-only JSONL file per run with a `kind` per line: the frame-flow trace
(`receiver`, `dequeue`, `frame`) and, with `ledgers: true`, the ledgers `rtsm eval`
reads. Field-by-field reference and the join keys: [Diagnostics & Ledgers](../guides/diagnostics.md).

## Logging

```yaml
logging:
  periodic_summary: true
  summary_interval_s: 10.0
```

---

## Next Steps

- [Architecture](../concepts/architecture.md) — Understand the system design
- [REST API](../api/rest-api.md) — API reference
- [Benchmarks](../benchmarks.md) — Performance data per backend
