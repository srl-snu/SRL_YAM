# Step 6: state estimation

![live lamp tracking, 8x](../docs/media/state_estimation_lamp_live.gif)

Live 6-DoF object poses from the 3 booth cameras during teleop, as input for a state-based policy. Left: top camera only (computed afterwards on the same recording). Right: all 3 cameras, live. Shown 8x; no outline = tracker reports the part as lost.

> - No policy has been run on these poses yet.
> - The code here is a later, more general version (not only for the lamp). The video and the table below come from the earlier version.
> - This version has been tested on recordings only, not on live cameras.

## Method
1. **Calibrate**: ChArUco board for top camera + hand-eye for both wrist cameras, so their pose follows from the arm joints.
2. **Initialize**: [FoundationPose](https://github.com/NVlabs/FoundationPose) finds each part from its mesh in one top-camera picture. It is not used after that.
3. **Track**: keep several pose guesses per part and score each against outline + depth in all 3 cameras together. The robot is masked out using the arm joints.
4. **Constrain**: untouched parts may only move a little, held parts are expected to move with the gripper, and parts may not pass through each other, the grippers or the table.

## Setup
| Machine | Needs |
|---|---|
| Robot computer | i2rt_SRL robot server (`ROBOT_PORT`), python with `pyrealsense2` and `portal`, D455 top + 2x D405 wrists, SSH key login from the workstation. No file is written there |
| Workstation | NVIDIA GPU (tested: RTX 5090), [FoundationPose](https://github.com/NVlabs/FoundationPose) with its weights in `FOUNDATIONPOSE_DIR`, its python env (`SE_PY`) with torch, nvdiffrast, pytorch3d, open3d, trimesh, scipy, opencv-python |

- Meshes: [furniture-bench](https://github.com/clvrai/furniture-bench), folder `furniture_bench/assets/furniture/mesh` (`FURNITURE_MESHES`). It has the lamp; put chair meshes in `chair/` there yourself.
- Fill in the step 6 part of `paths.env`.

## Calibrate
Once per camera set-up. Everything lands in `$SE_WORK`, nothing in the repo. The scripts only read cameras and joints; you move the arms by teleop.

```bash
source paths.env && cd $SRL_YAM/6_state_estimation
$I2RT_PY calibrate/export_robot.py                         # arm model from i2rt_SRL
$SE_PY calibrate/read_cameras.py TOP LEFT RIGHT            # the 3 camera serial numbers -> $SE_WORK/setup.json
$SE_PY calibrate/board.py $SE_WORK/board.png                      # print: 14 x 9 squares of 20 mm, 15 mm markers
# measure the rough board place by ruler -> "board_start" in setup.json; start teleop, both arms down
$SE_PY calibrate/capture.py left  day1                     # the window says where to move; shots are automatic
$SE_PY calibrate/capture.py right day1
$SE_PY calibrate/capture.py left  day1 --sweep 20          # slow motion, for the joint / picture time offset (then right)
$SE_PY calibrate/solve.py day1                             # prints the errors, writes handeye_DATE.json
```
- Two board places (left and right on the table) are better than one: move the board and run `capture.py` again with a larger `--shots`.
- Put the printed file name into `"handeye"` of `setup.json`.
- [`setup.example.json`](setup.example.json) shows all fields, with made-up values. Picture regions of our top camera are in `config.py`.

## Run
Parts flat on the table, apart from each other, arms away; teleop on.

```bash
$SE_PY live.py --name test1                                # window + recording; q = stop
OBJ=chair $SE_PY live.py --name chair1                     # other object: objects/chair.json (example, untested)
$SE_PY live.py --rec $SE_WORK/live/test1/pictures.raw3 0   # play a recording from picture 0 instead of the cameras
```
New object: add `objects/NAME.json` with its meshes, then check it with `OBJ=NAME $SE_PY object_shape.py`.

## Output
`$SE_WORK/live/NAME/`

| File | Content |
|---|---|
| `poses.csv` | per picture and part: time, `state` (seen, covered, held, lost), `confidence` 0-1, pose of the mesh in the left and right arm base (`x y z` in m, `qx qy qz qw`), `delay_ms`, `angle_sure` (0 = the angle may be off by 10° or more) |
| `joints.csv` | both arms at the picture time: 6 joints (rad), gripper 0-1 |
| `pictures.raw3` | all camera pictures, about 210 MB per second |
| `speed.json`, `check.json`, `events.txt` | rate and delay, start-up check, grasps and releases |

Do not use poses with state `lost`.

## Files
| File | Purpose |
|---|---|
| `live.py` | cameras + joints -> tracker -> window and recording |
| `tracker.py`, `object_shape.py`, `arm.py` | tracker; shape data from the meshes; robot mask |
| `start.py` | first poses with FoundationPose |
| `config.py`, `robot_model.py`, `objects/` | paths and set-up; arm model; one file per object |
| `recording.py`, `play.py`, `save_pictures.py` | recordings (used by `live.py`) |
| `calibrate/` | board, guided capture, hand-eye solver |
| `robot_pc/` | read-only camera and joint readers, sent over SSH |

## Result (earlier version)
FurnitureBench lamp (base, bulb, hood), one teleop assembly not used for tuning, RTX 5090: 30 Hz for 162 s, no skipped frames, 72 ms delay.

| | Top only | 3 cameras (live) |
|---|---|---|
| Reported lost, 106 s shown in the video: base / bulb / hood | 23% / 39% / 6% | 0% / 12% / 6% |
| Within 10 mm and 5°: base | 6/20 | 14/20 |
| Within 10 mm and 5°: bulb* | 6/20 | 14/20 |
| Within 10 mm and 5°: hood | 19/20 | 20/20 |

20 random frames against hand-checked poses. *In 8 of the 20 frames only the bulb's position could be checked, not its angle. Once the bulb is in the base, some reference poses assume the parts stand upright, because the cameras cannot show a small lean.

## Limits
- Earlier version: base and bulb angles are often wrong while the bulb is being plugged in and in the finished lamp (there about 11° and 17°, assuming the lamp stands upright).
- A wrong pose can still be reported as fine: all 12 misses of the 3-camera run above were. `angle_sure` was added for this, but it is cautious: often 0 when the angle is right.
- Needs a mesh per part, dark parts on a light table, and parts lying apart at the start.
- Only tested on the lamp so far. Six parts (full chair) were too slow for 30 Hz in a rehearsal with a drawn chair; `objects/chair.json` has four.
- Only one pair of plugged-in parts is followed as one shape at a time.
- If a camera is bumped, calibrate again. The start-up check warns when one has moved.
