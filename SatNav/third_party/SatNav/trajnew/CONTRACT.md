# trajnew adapter — interface contract (authoritative)

Goal: run SatNav on the **RemoteUAV `traj_new`** dataset with MeanflowVLN's observation model,
success rule (**inscribed-circle IoU ≥ 0.6**, plus bidirectional centre containment) and metrics
(**SR, SPL, GP**, oracle variants), while keeping all original SatNav code paths intact.

Do not change this file's contracts without telling the Lead. Everything below is verified against
MeanflowVLN source (`MeanflowVLN/agent.py`, `MeanflowVLN/env_mapdataset.py`,
`MeanflowVLN/utils/compute_iou.py`) and against real `traj_new` episodes.

---

## 1. Source data

```
ANNO = /home/my123/Documents/RemoteUAV/datasets/annotations/traj_new
  train_data.json (8371 items)  val_seen_data.json  val_unseen_data.json (937)  t_unseen_data.json
IMAGES = /home/my123/Documents/RemoteUAV/datasets/train_images/<map_name>.tif   (846 files, ~23 GB)
```
Each JSON file is a **list** of items with keys:
`angle, des_altitude, des_distance, des_object_cls, des_object_name, gps_botm_left, gps_top_right,
gt_path_corners, instructions, lat_ratio, lng_ratio, map_name, move_angle, move_angle_text,
obj_description, obj_surroundings, route_index`.

* `gt_path_corners`: `list[step]` of 4 points, each `[lat, lon]` (degrees), **view footprint** of that
  GT step (front edge = points 0→1, back edge = points 3→2; sides 0→3, 1→2).
* `gps_botm_left = [lat, lon]` (south-west corner of the map), `gps_top_right = [lat, lon]` (north-east).
* `lat_ratio` / `lng_ratio`: degrees per pixel. Both are equal in this dataset; MeanflowVLN uses
  **`lat_ratio` for both axes** — replicate that exactly.
* `angle`: start heading (deg, 0 = north, clockwise). Verified: equals `heading(gt_path_corners[0])`.
* `des_altitude`: destination altitude in metres; `des_distance`: metres to destination.
* Constant: **`M_PER_DEG = 11.13 * 1e4`** (MeanflowVLN's degree→metre factor used for altitude, path
  length and SPL).

## 2. Geometry (must be a faithful port)

Heading of a footprint:
```python
def get_direction(start, end):            # points are [lat, lon]
    vec = np.asarray(end) - np.asarray(start)
    a = math.degrees(math.atan2(vec[0], vec[1]))   # atan2(dlat, dlon)
    return (360 - a + 90) % 360
heading(quad) = get_direction(quad.mean(axis=0), (quad[0] + quad[1]) / 2)   # front-edge midpoint
```
Consequences (unit-tested): heading 0 ⇒ forward = +lat; heading 90 ⇒ forward = +lon;
moving forward by `d` degrees adds `d * (cos h, sin h)` to `(lat, lon)`;
rotating the quad by `+Δ` (counter-clockwise in the `(lat, lon)` plane) adds `Δ` to the heading.

Footprint scale:
```python
edge_m(quad) = 0.5 * (norm(q[1]-q[0]) + norm(q[2]-q[3])) * M_PER_DEG    # metres
```
Altitude of the agent (metres) uses this edge length; MeanflowVLN lets an action target any altitude in
`[10, 650]` (`ratio*640 + 10`).

Pixel coordinates (map raster, y down):
```python
x = round((lon - gps_botm_left[1]) / lat_ratio)
y = round((gps_top_right[0] - lat) / lat_ratio)
```

Render (MeanflowVLN `_get_obs`):
```python
W = H = view_size                                   # MeanflowVLN uses (224, 224); configurable
dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], np.float32)
src = np.array([gps_to_px(p) for p in quad], np.float32)      # quad order preserved
M = cv2.getPerspectiveTransform(src, dst)
img = cv2.warpPerspective(scene_bgr, M, (W, H))     # map read with cv2.imread(path, 1) at native size
obs_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # sim exposes RGB; MeanflowVLN fed BGR —
                                                    # keep the warp/pixels identical, only channel order converted
```

Action step (MeanflowVLN `move_view_corners`), applied in exactly this order with MapBox bounds checks
after each stage; on a failed stage return the corners from before that stage:
1. **zoom**: `edge_now_m = norm(c[1]-c[0]) * M_PER_DEG`;
   `delta_deg = 0.5 * (altitude_m - edge_now_m) / M_PER_DEG`; grow/shrink each corner outward from its
   two neighbours by `delta_deg` (see `change_corner` in `MeanflowVLN/agent.py:224-320`).
2. **rotate** about the centroid by `+angle` degrees in the `(lat, lon)` plane
   (`[[cos, sin], [-sin, cos]]` on `(lat, lon)` is MeanflowVLN's `rotation_anticlock(-angle, p)`).
3. **move forward** by `distance` degrees along the footprint normal (`move_view_corner_forward`,
   same function).
Result direction: `(heading_before + angle) % 360`.

MeanflowVLN action decode (`agent.py:914-927`), given `a = [forward_ratio, right_ratio]` with
`max(|a|) <= 1` and optional `altitude_ratio in [0,1]`:
```python
a_direction = ((math.atan2(a[0], a[1]) / math.pi) + 2) / 2 % 1
angle_deg   = round(a_direction * 360)
distance_deg = norm(a) * (norm(corners[0] - corners[1]) / 2)   # degrees
altitude_m  = round(altitude_ratio * 640) + 10                 # when altitude_ratio supplied
new_corners, new_heading = move_view_corners(corners, angle_deg, distance_deg, altitude_m,
                                            gps_botm_left, gps_top_right, heading)
```

Inscribed-circle IoU (MeanflowVLN `utils/compute_iou.py`): convex hulls → largest circle inscribed in
each (centroid + `centroid.distance(nearest_points(centroid, poly.boundary)[1])` buffer) →
`intersection.area / union.area`; invalid polygons → `0.0`.

## 3. Episode mapping (`trajnew/dataset.py`)

`TrajNewDataset(config)` — `config` is the `DATASET` node:
```
TYPE: TrajNew
SPLIT: train | val_seen | val_unseen | t_unseen     # → <SPLIT>_data.json
ANNO_DIR: /home/my123/Documents/RemoteUAV/datasets/annotations/traj_new
SCENES_DIR: /home/my123/Documents/RemoteUAV/datasets/train_images
LIMIT: -1                      # optional cap (evaluation convenience)
```
Public API (mirrors `SatNavDataset`): `.episodes -> List[VLNEpisode]`, `.scenes_dir`,
`.get_episode_iterator()`, `.split`.

Per item → one `VLNEpisode`:
* `episode_id = f"{map_name}:{route_index}:{index}"` (unique; `route_index` looks like `"0_0"`)
* `scene_id = map_name` (str)   * `scene_path = IMAGES/<map_name>.tif`
* `start_position = [lon, lat, alt_m]` from `gt_path_corners[0]` (centre + `edge_m`)
* `start_rotation = heading(gt_path_corners[0])`
* `goals = [NavigationGoal(position=[lon, lat, alt_m] of gt_path_corners[-1])]`
* `reference_path = [[lon, lat, alt_m] per GT footprint]`
* `instruction = InstructionData(instruction_text=item["instructions"])`
* `trajectory_type = "TrajNew"`, `trajectory_subtype = move_angle_text`
* `aux_info` (**required keys**, consumed by simulator/task/metrics):
  ```
  gt_path_corners : list[list[[lat, lon]]]      # exact source quads (float, never rebuilt)
  gps_botm_left   : [lat, lon]
  gps_top_right   : [lat, lon]
  lat_ratio       : float
  lng_ratio       : float
  map_name        : str
  des_object_name : str
  des_altitude    : float                        # metres, destination
  des_distance    : float
  heading         : float                        # item["angle"]
  move_angle      : float
  split           : str
  raw_index       : int
  ```
* `split` field set from config.

Loading must be lazy enough for 8371 train items (JSON load is fine: 31 MB) and must not open `.tif`
files at construction time.

## 4. Simulator (`trajnew/simulator.py`) — selected via `SIMULATOR.CLASS: trajnew.simulator.TrajNewSimulator`

State = **exact corner quad** `(4, 2) float64` in `[lat, lon]`, plus `scene_id`, plus heading.
Constructed by `create_simulator(config, scenes_dir)` → signature `__init__(self, config, scenes_dir)`.

Config (`SIMULATOR` node):
```
CLASS: trajnew.simulator.TrajNewSimulator
VIEW_SIZE: 224          # rendered RGB = VIEW_SIZE x VIEW_SIZE
FORWARD_STEP_SIZE: 10   # metres, discrete MOVE_FORWARD
TURN_ANGLE: 15          # degrees, discrete TURN_LEFT/RIGHT
MIN_ALTITUDE: 10        # metres (MeanflowVLN action range)
MAX_ALTITUDE: 650
MAP_CACHE_SIZE: 4       # LRU of decoded maps (a 3000x5000 tif ≈ 45 MB in RAM)
ALTITUDE_STEP: 50       # metres, optional discrete MOVE_ALTITUDE_UP/DOWN
```

Required methods (SatNav `Simulator` ABC):
| method | behaviour |
|---|---|
| `reset(scene_id)` | forget pose, remember `scene_id`, return `{}` (map loads lazily) |
| `set_episode(episode)` | **(extra)** store episode → exact `gt_path_corners[0]` as the initial quad, set heading. Called by `TrajNewTask.reset` before `set_agent_state`; if absent, `set_agent_state` rebuilds a square quad from `(position, rotation, altitude)` |
| `set_agent_state(position, rotation)` | `position=[lon,lat,alt_m]`; rebuild square quad with edge `alt_m / M_PER_DEG` centred at `(lat, lon)` and heading `rotation` |
| `get_agent_state()` | `AgentState(position=[lon,lat,alt_m], rotation=heading_deg)` derived from the current quad |
| `step(action)` | supports **both** discrete and continuous actions, returns observations |
| `get_observations()` | `{"rgb": uint8 (VIEW_SIZE, VIEW_SIZE, 3) RGB}` |
| `sensor_suite` | `{"rgb": {"width": VIEW_SIZE, "height": VIEW_SIZE}}` |
| `action_space` | list of supported action names (documentation) |
| `geodesic_distance(a, b)` | metres, haversine on `[lon, lat, alt]` (alt ignored) |
| `is_navigable(position)` | centre inside `[gps_botm_left, gps_top_right]` |
| `get_corners()` | `(4,2) float64` copy in `[lat, lon]` |
| `register_scene_path(scene_id, path)` | **(extra)** map name → tif path override (Env calls it when present) |
| `close()` | drop cached maps |

Accepted `step` actions:
* `"MOVE_FORWARD"` → move `FORWARD_STEP_SIZE` metres along heading (distance_deg = m / M_PER_DEG)
* `"TURN_LEFT"` → heading `-TURN_ANGLE`; `"TURN_RIGHT"` → `+TURN_ANGLE`; `"STOP"` → no motion
* `"MOVE_ALTITUDE_UP"/"MOVE_ALTITUDE_DOWN"` → altitude ±`ALTITUDE_STEP` (zoom), clamped
* `dict`/`list` continuous form, MeanflowVLN semantics (`{"forward": f, "right": r, "altitude": a}`
  or a length-3 sequence `[f, r, a]`, values `f, r ∈ [-1, 1]`, `a ∈ [0, 1]` or `None`);
  `{"stop": True}` only flags stop; `{"hold": True}` is an explicit **no-op** that does not flag
  stop (used by teacher forcing / `--policy gt` so an exact quad installed with `set_corners` survives
  the step bit-identically — a zero continuous action cannot do this because the altitude channel is
  quantised to `round(640*a)+10` whole metres).
  Exact decode (equivalent to `MeanflowVLN/agent.py:914-927`, where the trained vector is stored
  `[right, forward]` because the teacher solves it in the basis `right = (c1+c2)/2 - centre`,
  `forward = (c0+c1)/2 - centre`):
  ```
  theta_deg = degrees(atan2(r, f)) % 360          # clockwise from current heading
  distance_deg = hypot(f, r) * 0.5 * norm(corners[0] - corners[1])
  target_alt_m = 10 + 640 * a                     # a is a [0,1] ratio, not metres
  corners, heading = move_view_corners(corners, theta_deg, distance_deg,
                                       target_alt_m, gps_botm_left, gps_top_right, heading)
  ```
  So `{"forward": 1, "right": 0}` = straight ahead, `{"forward": 0, "right": 1}` = strafe right,
  `{"forward": 0, "right": 0, "altitude": a}` = altitude-only zoom. MeanflowVLN rounds
  `theta_deg` to int and `target_alt_m` to int; keep degrees/ratios as floats internally, rounding
  only matters for byte-exact parity with their agent actions.
* Boundary rejection must follow MeanflowVLN (stage-wise; rejected stage keeps prior corners) and must
  never move the footprint centre outside the map box.

Rendering must produce **byte-identical pixels to MeanflowVLN `_get_obs`** (same `cv2` calls, same
`dst` ordering, same native-resolution map) — verified in `trajnew/tests/test_simulator.py`.

## 5. Task + measures (`trajnew/task.py`, `trajnew/measures.py`)

`Env` gains optional `TASK.CLASS` support (Lead's change, default `VLNTask` unchanged):
```
TASK.CLASS: trajnew.task.TrajNewTask      # default (absent) = satnav.task.vln_task.VLNTask
```
`TrajNewTask(task_config, simulator)` subclasses `VLNTask` but:
* `reset(episode)` → `sim.set_episode(episode)` then normal SatNav reset flow.
* `step(action)` → accepts discrete **and** continuous actions: does not run `Action.is_valid_action`
  on dict/list actions; `"STOP"` still sets `is_stop_called`; every measure is updated with the raw
  action and the simulator.
* `get_metrics()` → dict of the metrics below (flat floats, no None).

Metrics (names are the evaluation contract):
| key | meaning |
|---|---|
| `distance_to_goal` | metres, centre → goal centre |
| `iou` | inscribed-circle IoU of current footprint vs goal footprint |
| `success` | `1.0` iff final `iou >= TASK.IOU_THRESHOLD` (0.6) **and** goal centre inside predicted quad **and** predicted centre inside goal quad; `0.0` otherwise (`TASK.REQUIRE_STOP: false` by default = MeanflowVLN behaviour; `true` additionally requires `STOP`) |
| `sr` | `100 * success` (MeanflowVLN reporting scale) |
| `oracle_success` | `1.0` iff any step satisfied the `iou` threshold (+ same containment check) |
| `oracle_sr` | `100 * oracle_success` |
| `spl` | `success * gt_net_length_m / max(path_length_m, gt_net_length_m, 0.01)` |
| `spl_percent` | `100 * spl` |
| `gp` | `gt_net_length_m - dist_m(final centre, goal centre)` (**can be negative**) |
| `oracle_gp` | `gt_net_length_m - min over steps dist_m(centre, goal centre)` |
| `path_length` | metres, sum of centre-to-centre displacements × `M_PER_DEG` |
| `gt_length` | metres, sum of GT centre displacements × `M_PER_DEG` |
| `gt_net_length` | metres, straight line start centre → goal centre × `M_PER_DEG` |

Definitions exactly mirror `MeanflowVLN/env_mapdataset.py:851 _eval_item`:
`trajectory_lengths = Σ||path[i]-path[i-1]|| * M_PER_DEG`, `gt_net_lengths = ||gt[0]-gt[-1]|| * M_PER_DEG`,
`gp = gt_net_lengths - ||path[-1]-gt[-1]|| * M_PER_DEG`,
`spl = success * gt_net_lengths / max(trajectory_lengths, gt_net_lengths, 0.01)`.
`TASK.IOU_THRESHOLD: 0.6` must be configurable; measures read it from `TASK`.

Aggregation: SatNav's `aggregate_run` averages each metric, so mean(`sr`) / mean(`spl_percent`) /
mean(`gp`) are the reported numbers; `trajnew/scripts/report.py` prints a MeanflowVLN-style table
(`sr`, `oracle_sr`, `spl`, `gp`, `oracle_gp`, `gt_length`, `lengths`) from `summary.json`.

## 6. Rollout policy contract

Evaluation uses SatNav's official `satnav.evaluation.Evaluator` +
`satnav.evaluation.PolicyAdapter` protocol (`reset(context)`, `act(observation) -> PolicyStep`,
`close()`); observation dict = `{"rgb", "instruction": {"text"}, "agent_pose"}`.
A reference "goal-seeking" policy (`trajnew/policies/goal_follower.py`) exists for smoke tests; it is
**not** part of the metric contract.

## 7. Environment / runtime rules

* `conda activate Detectron2`; `CUDA_VISIBLE_DEVICES=1` **always** (GPU0 is owned by another job).
* No `rasterio`/`pyproj` in this env ⇒ never touch `satsim`; `traj_new` maps are plain `cv2.imread`.
* Dataset paths above are fixed; configs must use them.
* Tests must run offline: `cd SatNav && python -m pytest trajnew/tests -q` with `CUDA_VISIBLE_DEVICES=""`.
