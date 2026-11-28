# Evaluating a Bag (`rtsm eval`)

`rtsm eval` runs the pipeline headlessly on a recording — a ROS 1 `.bag`, a rosbag2 directory, a bare `.mcap` or a Lens recording — and writes everything a report needs: the frame-flow trace, the pose / observation / view ledgers, the final memory, and the settings that produced them. Then it writes the report: `metrics.json` (every per-object, per-cluster and per-frame result as data) and `report.md` (the number sheet). No server, no dashboard, no shared state: each run gets its own directory and its own vector store, and the packaged configuration is never written.

```bash
pip install "rtsm[eval]"
rtsm eval recordings/session1_bag                       # our own layout, deployed settings, one run
rtsm eval recordings/session1 --repeats 3               # a Lens recording, three same-input runs -> every number carries its floor
rtsm eval rgbd_dataset_freiburg3_long_office_household.bag --mode dense --out eval_output/fr3
rtsm eval my_rosbag2 --mode every_frame --max-frames 500 --set io.bag.topics.depth=/camera/aligned_depth_to_color/image_raw
rtsm report eval_output/fr3                             # regenerate metrics.json + report.md from the run directories (no GPU)
```

## What a run does

1. Resolves the settings: the **sensor clock**, the ingest lane (**lossless** by default: nothing is dropped, the producer waits; or the deployed policy with `--set ingest.policy=latest`, for a timing run), the keyframe rule and the non-keyframe throttle for the chosen mode, the gate mode, and records the config fingerprint, the commit and the versions in `resolved.json`.
2. Probes a bag first (`bag_probe.json`): topics, pose source, registration. A bag v1 cannot read is refused with the reason before any model loads (see [Reading Bags](bags.md)).
3. Loads the models once, then for each repeat builds a fresh runtime — memory, index, gate, sweep cache, queue, pipeline, event log — through the same factory the live runner uses (`rtsm/engine.py`), with diagnostics, the ledgers and the per-drop detail (`diagnostics.track_drops`) on, so the frame line locates every candidate the filter or the selection dropped.
4. Feeds the input through the bag source (or the replay source) as fast as the queue accepts, or at `--speed` times its recorded rate, runs the pipeline until the source is done and the queue is empty, force-flushes every object to the run's vector store, and writes `summary.json`.
5. `repeats.json` collects the per-run fingerprints and counts; `identical_fingerprints` says whether N runs agreed.
6. Writes the report over the run directories (`metrics.json` + `report.md`, below). `--no-report` skips it; `rtsm report <dir>` writes it later.

## Modes (cadences)

| | `as_deployed` (default) | `dense` | `every_frame` |
|---|---|---|---|
| cadence | **deployed** | **representative** | **exhaustive** |
| keyframes | every `ingest.keyframe_every_n` admitted frames (the source's own keyframes when it flags them) | every `eval.keyframe_interval_s` of sensor time (1.0 s) | as `dense` |
| non-keyframe throttle | `ingest.nonkf_min_interval_s` | `1 / eval.process_rate_hz` (5 Hz → 0.2 s) | **none** — every frame the input contains is admitted |
| sweep gate | **enforced** | **shadow**: the decision is logged as `gate_shadow` on the dequeue line, the frame is processed anyway | shadow |
| what it answers | what the deployed system would have remembered — the determinism anchors are defined on it | what the perception could have seen at a steady cadence | whether a detector failure hides behind the throttle: the only frames not processed are the ones the frame-quality gate rejects or whose tracking is not normal, both logged with a reason |
| cost | 53 frames on session1 | 195 frames on session1 | every frame: a 5-minute 30 Hz bag is ~9 000 frames, about 30 min per repeat on a desktop GPU with the dual backend |

`as_deployed` is exactly what `python -m rtsm --replay` / `--bag` does, so a run on `recordings/session1` reproduces the G1-B anchor (124 objects / 65 confirmed at 53 processed frames, fingerprint `ad6f71a5b89c8506`). Under `dense` and `every_frame` every view-based number in the report is also given **masked** — restricted to the frames the deployed gate would have admitted — so the observation metrics can be read at either cadence. The keyframe rule under `every_frame` stays the interval rule on purpose: the memory's position update trusts keyframes far more than other frames, so making every frame a keyframe (or none) would change what the memory does, not only how often it looks. The report always states the cadence that produced its numbers.

## The run directory

```
eval_output/<input>-<mode>-<stamp>/
  resolved.json      the resolved settings, cadence, config fingerprint, commit (+ dirty flag and diff digest), versions, the model files the config names (size, sha256, or exists: false), the hub model ids, the compute (gpu, cuda, device_model, power_mode), the pacing (speed), the ingest policy as configured and as resolved, and gt_dir / gt_reference (the ground-truth sidecar the run was scored against and the hand-checked reference applied to it, or null)
  bag_probe.json     (bags) topics, pose source, registration
  repeats.json       fingerprints / counts / wall time per run, identical_fingerprints, aborted (per run: null, max_wall_s or source_error)
  metrics.json       every metric per run + the aggregate with floors; per-object / per-cluster / per-frame records; with --gt, a gt block per run (the match of every RTSM object, the observable true objects, the label confusion) and gt.* scalars in the aggregate
  report.md          the number sheet
  run_1/
    events.jsonl     the frame-flow trace + the pose / obs / view / mem / det ledgers (schema 4, ledgers schema 5)
    summary.json     counts (receiver decisions, dequeue outcomes, gate shadows), the memory (every object in the /objects shape + the fingerprint), latency and segmentation aggregates, the source's statistics (its error, when it stopped on one), aborted
    faiss/           this run's vector store
    crops/           (--save-crops) the memory's per-object JPEG snapshots, <id>/<k>.jpg + index.json
  run_2/ …
```

`summary.json.memory.fingerprint` is the sha256 of the sorted multiset of `(label_primary, xyz rounded to 3 decimals, hits, confirmed)` — the same definition the determinism gates use (the session1 anchor above).

A run that did not see its whole input is recorded as aborted. `summary.json.aborted`, and the list in `repeats.json`, is `null` for a whole run, `max_wall_s` when `--max-wall-s` cut it short, and `source_error` when the bag reader or the replay of a recording stopped on an error. The error is then in `summary.json.source.error` (a replay also says how far it got: `replayed` of `messages`), its traceback is in the console, and `rtsm eval` exits with status 1. Such a run has fewer frames and another fingerprint than a whole one, so it is not a repeat of one.

## The report

Every number is computed per run from the ledgers alone (`rtsm/evaluation/metrics.py`), then aggregated over the N same-input repeats (`rtsm/evaluation/report.py`). The **floor** of a number is its spread (max − min) across the runs: what the system shows on identical input, below which a difference between two bags or two versions means nothing. Fewer than three runs cannot establish a floor and the report says so at the top. The report is a pure function of the run directories — no wall-clock stamps — so `rtsm report` reproduces it byte for byte. No ground truth and no labels are needed; the label numbers use each observation's top-1 scored label (the detector's label first; under `segmentation.labels.prompt_free_primary: classifier` a prompt-free model's name stays out and the CLIP vocabulary classifier's label leads).

| section | what it measures | how | caveat |
|---|---|---|---|
| Frames and admission | how many frames the input had, how many the receiver admitted, throttled or dropped, how many the pipeline processed or rejected, the sensor-time gap between processed frames | the `receiver` / `dequeue` lines | under shadow: how many processed frames the deployed gate would have rejected |
| Pose stream | rate, span, jitter, gaps, tracking-limited episodes, discontinuities (a step larger than 0.5 m + 1 m/s · dt), depth-valid and confidence-2 fractions | `pose_health` over the `pose` ledger | the discontinuity rule is a detector, nothing acts on it |
| Memory | objects and confirmed at the end, objects **created** over the run, **transient** objects (created but not in the final memory: an expired proto or an evicted object), survivors with a single hit, matches the associator made without scoring | the `obs` ledger joined to `summary.json.memory` | the fingerprint covers the survivors only |
| Spatial clusters | groups of objects whose median raw positions lie within the cluster radius — the proxy for one physical object; duplicates = objects − clusters, over the run and in the final memory; counts at ½×, 1× and 2× the radius | leader clustering in creation order: a track joins the nearest existing leader within the radius, else starts a cluster; deterministic, no chaining | two real objects closer than the radius fall into one cluster; a duplicate farther than the radius is not seen; the default radius is the associator's own distance gate (`assoc.gate_dist_base_m`) so a duplicate inside it is one the associator could have matched by position |
| Detection over in-frustum views | for every processed frame whose `view` line lists a cluster member: **re-identified** (a member matched), **duplicated** (a member created instead — a segment was found there, the memory did not recognise it), **missed**; the detection rate (re-identified + duplicated) and the re-identification rate; by expected range | the `view` ledger joined to the `obs` ledger on the frame stamp | the frustum is occlusion-agnostic (`v1_occlusion_agnostic`): an object behind another counts as a view, so every rate is a lower bound |
| Label disagreement | per object `1 − modal share` of its top-1 labels, the distribution over objects with ≥ 2 observations, clusters whose surviving objects carry different primary labels | `label_topk[0]` per obs line (the detector's label first, or the vocabulary classifier's under `prompt_free_primary: classifier`; `detector_label` keeps the detector's own name) | vocabulary noise counts as disagreement |
| Position scatter | per object with ≥ 3 observations, the residual of each raw observation to the object's median, split into the component **along** the camera-to-object ray (depth) and the **lateral** remainder; pooled RMS, per range bin, and a least-squares line of \|along\| against range | `p_world` and `cam_t_wc` per obs line | the median is the reference, not a ground-truth position |
| Duplicate spawns | a `created` line within the cluster radius of an earlier object that was **alive** at that stamp (a survivor, or observed less than `object.proto_ttl_s` earlier); how many happened while the original was in the frustum; the reason class from the created line's audit fields: `not_in_index` (the proximity index returned nothing), `gated` (nearby but no candidate passed the distance / z / reprojection gates), `low_similarity` (a candidate passed the gates, the best cosine was below `assoc.cos_min`), `other` | the `obs` ledger | alive is approximated from the ledgers (no removal line exists) |
| Revisits | the presence frames of a cluster split into visits at gaps ≥ `eval.metrics.revisit_gap_s` of sensor time; every visit after the first is a revisit: **re-identified** (a member matched during it), **duplicated** (a member created and none matched), **missed**; the re-identification **lower bound** = re-identified / revisits | the `view` + `obs` ledgers | missed and duplicated revisits both count as failures — an occluded object is a miss here |
| Worst moments | processed frames scored by misses + 2 × duplicate spawns (+ 1 when the frame-quality gate rejected the frame), plus pose gaps, discontinuities and tracking-limited episodes, each with the sensor stamp and the seconds since the first pose line | all of the above | scrub to the stamp in your bag viewer |
| Largest clusters | the clusters with the most observations: members, survivors, first/last seen, re-identification rate, visits, top labels, surviving labels | | |

`metrics.json` holds, per run, `scalars` (every number above, flat), `clusters`, `objects`, `frames`, `duplicate_spawns`, `worst_moments` (each object and cluster carries the stamps of the frames it was seen and missed on — the object-anchored moment retrieval), and under `aggregate` the floors plus the clusters of run 1 matched across the other runs (`clusters_across_runs`: how many are present in every run). Comparing against a *stored* baseline — another bag, another model version, another site — is not part of the free report.

Parameters live under `eval.metrics` in the configuration: `cluster_radius_m` (null = `assoc.gate_dist_base_m`), `cluster_radii_m` (the sensitivity radii), `revisit_gap_s`, `range_bin_m`, `min_obs_scatter`, `worst_n`, `moments_cap`. Override them like any other key (`--set eval.metrics.cluster_radius_m=0.3`), for `rtsm eval` and `rtsm report` alike.

## Scoring against simulator ground truth

A run on a bag recorded in a simulator can be scored against the simulator's own truth. The Isaac Sim bridge (`rtsm-isaacsim`) writes, beside its bag, a sidecar with the scene's labelled props (stable id, prim path, class, oriented 3-D box in world metres) and, per frame, which props are in the image and how large (`objects.json`, `gt.jsonl`, `meta.json`, schema 1). Pass it with `--gt`:

```bash
rtsm eval recording_bag/ --repeats 3 --gt recording_gt/
rtsm report eval_output/<dir>/              # rescoring later needs no flag: the path is in resolved.json
```

The report gains a "Ground truth" section and `metrics.json` the `gt.*` scalars, each with a floor across repeats like every other number:

- **objects**: how many RTSM objects lie on a labelled prop (precision, also for engine-confirmed objects), and how many confirmed objects lie on no labelled prop;
- **truth**: how many observable true objects got an RTSM object (recall), and how many got more than one (duplicates);
- **position**: the distance from the RTSM position to the true box (0 inside), median and p90;
- **labels**: agreement between RTSM's label and the true class, exact or through a synonym map, and the disagreements;
- **revisits**: when a recalled true object comes back into view after the revisit gap, whether RTSM re-identified it, duplicated it or missed it; this is the number the report's re-identification lower bound stands in for when there is no truth;
- **detection**: per processed frame, the detector's 2-D boxes against the true objects' boxes at IoU 0.3.

The match rule is geometry only: an RTSM object is assigned to the smallest true box within 0.15 m of its position, preferring props that were in view in a frame where the object was observed; labels never take part, so the label numbers are not circular. A true object is *observable* when it covers at least 1000 pixels in at least two processed frames. Three caveats: the true class names come from the scene's prop names through the bridge's label table, not from a human annotation; the scene labels props but not walls, floors or ceilings, so an object on no labelled prop may still sit on real geometry and the precision numbers are lower bounds; and an RTSM position that lies within the margin of a small prop sitting on a large one is assigned to the small prop. `rtsm report --gt-margin M --gt-min-pixels PX` rescores with other thresholds.

### A hand-checked reference for the scene

A simulator knows geometry, not names. The sidecar's classes come from a table over the scene's prop names, and a scene often builds one piece of furniture from several prims (a reception desk as two straight pieces and two corners). A reference file, checked once by a person against renders of the props, corrects that before scoring:

```yaml
schema: 1
scene: Isaac/Environments/Office/office.usd
objects:                                  # prim path -> what a person calls it
  /Root/SM_Sofa9_331: {class: sofa, status: confirmed}
  /Root/SM_PaperTablet5: {status: ignore} # a sheet of paper: not an object, never scored
groups:                                   # several prims that are one object
  reception_desk_1: {class: desk, status: corrected, members: [/Root/SM_ReceptionTableStraight4_460, /Root/SM_ReceptionTableStraight5]}
```

```bash
rtsm eval recording_bag/ --gt recording_gt/ --gt-reference office.reference.yaml
rtsm report eval_output/<dir>/ --gt-reference office.reference.yaml
```

`status` is `confirmed` or `corrected` (hand-checked), `unverified` (looked at, could not tell) or `ignore`. Props the file does not name keep the sidecar's class and count as unverified. A group is matched by any of its members' boxes, is observable by its members' summed pixels, and counts once for recall and duplicates. An RTSM object on an ignored prop is neither a match nor a phantom: it leaves the precision denominators (`gt.objects.n_on_ignored`). Label agreement is reported per RTSM object, over every matched pair and over the hand-checked objects alone (`gt.labels_verified.*`), and per true object (`gt.labels_by_truth.*`: does the object have at least one RTSM object with an agreeing label), which a fragmented object cannot dominate; the hand-checked per-true-object number is the one to quote. Without a reference file nothing changes.

## Your own detector

If the bag already carries a detector's output as a `vision_msgs/msg/Detection2DArray` (or `Detection3DArray`) topic, RTSM can run on *those* detections instead of its own: the memory, the ledgers and the report are then about your detector.

```bash
rtsm eval my_bag --set segmentation.backend=external                       # the detections topic is auto-discovered
rtsm eval my_bag --set segmentation.backend=external --set io.bag.topics.detections=/perception/detections
```

How it works: the bag reader pairs each RGB frame with the detections message nearest in stamp (within `io.bag.pair_tolerance_s`; detectors publish after the image, so a frame waits up to a second for its message), the `external` backend turns the boxes into instance masks (the pixels within `segmentation.external.depth_band_m` of the box's median depth, or the box itself without depth), labels are the top hypothesis of each detection, CLIP embeddings are computed by RTSM from the crops exactly as for its own detectors, and everything downstream is unchanged. The `vision_msgs` definitions ship with RTSM (both the ROS 2 and the ROS 1 layouts), so a bag without embedded message definitions still reads. 3-D boxes are projected into the image through the bag's TF at the stamp and the camera intrinsics.

Scores: a detector that reports no confidence (the 2026 VLM detectors, for instance) is a first-class case. Its labels are stored with `segmentation.external.unscored_label_prior`, the observation ledger records `score: null` for them, and the report header says `scores: absent` so no label-confidence number is read as measured. The header always names the detector the numbers came from: our backend, or the topic and message type, with how many frames had detections and how many messages matched no frame.

Not supported in v1: masks from the detector (boxes only; a mask-refiner slot exists but only `none` is implemented), tracks (ids are carried, not used), proprietary formats (write an adapter against `rtsm.io.detections.DetectionsAdapter` and register it). `scripts/export_detections.py` writes a bag with RTSM's own detections as such a topic, which is how the path is gated and a demonstration of the format.

## Options

`--mode`, `--repeats`, `--out`, `--label`, `--max-frames` (bag inputs), `--max-wall-s` (abort a run and record it), `--speed` (pace the input at this multiple of its recorded rate; unset = as fast as the queue accepts), `--no-report`, `--save-crops` (write each object's JPEG snapshots into `run_N/crops/`, for report renderers), `--save-masks` (each selected candidate's mask on its `obs` line as COCO compressed RLE, for label export; about 0.3–2 KB per observation), `--gt DIR` (score every repeat against a simulator ground-truth sidecar; see above), `--gt-reference FILE` (with `--gt`: a hand-checked reference for the scene), plus the usual `--config` / `--profile` / `--set` overrides. Defaults live in the `eval:` block of the configuration.

## Timing run

`rtsm eval RECORDING --speed 1.0 --set ingest.policy=latest` plays the recording at its own rate through the deployed lanes, so the frames the pipeline cannot keep up with are superseded exactly as on the robot. The receiver lines carry the lane drops and the transport's arrival stamps (`t_arrival_mono`, `t_arrival_wall_utc`), the dequeue line the queue wait, the frame line the stage timings; `resolved.json` names the GPU and the CUDA version torch reports, the device model and, on a Jetson, the power mode, so a latency number is tied to the machine that produced it. The memory such a run builds is the deployed one, not the lossless one: compare timing runs with timing runs. Without `--speed` a non-lossless policy drops at the reader's pace, which means nothing; the run warns. The pace is an absolute schedule from the first frame, and `summary.json`'s `source.pace` says whether it was held (`late_frames`, `max_lag_s`): a bz2-compressed bag (the TUM distribution) decompresses slower than real time on most machines, so its "1×" is not 1× and the run says so; convert such bags once (`rosbags-convert`) before a timing run.

## For tooling built on the run directory

Other tools, including Calabi's paid compare, build on three things that are versioned and changelogged: the run-directory layout above, the ledger schema (5) and the `metrics_schema` in `metrics.json`, and the modules `rtsm.evaluation.metrics` (`MetricParams`, `compute_metrics`, `object_tracks`, `leader_clusters`), `rtsm.evaluation.report` (`run_dirs`, `run_metrics`, `aggregate`, `render_markdown`, `write_report`), `rtsm.evaluation.gt_scorer` (`load_sidecar`, `load_reference`, `apply_reference`, `GtParams`, `score_run`; the `gt` block and its `gt.*` scalars) and `rtsm.evaluation.ledger` (`read_events`, `by_kind`). A computation a tool needs that is missing here belongs in these modules, not in the tool.
