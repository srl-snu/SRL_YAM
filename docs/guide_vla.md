# Guide: VLA / imitation learning with this pipeline

End to end: demos in sim -> LeRobot dataset -> norm stats -> pi0.5 (openpi) or ACT (LeRobot) -> sim evaluation -> dry run -> real robot.
Software per step: see [Requirements](../README.md#requirements). Exact commands live in the step READMEs; this page explains the choices.

## 1. Collect demonstrations in sim
- For the chair leg, run step 3 as is ([`3_data_generation/README.md`](../3_data_generation/README.md)). Use only `booth032`
  (y=0.32 mount, slot booth; the defaults). Older y=0.34 data is deprecated.
- New object: add its USD as `assets/objects/usd/<name>.usda`, the visual mesh as `assets/objects/build/<set>/<name>/urdf/slot0.obj`,
  an entry in `3_data_generation/library_extra.json` (resting poses: quaternion, height, width) and in `graspable_objects.json`, and
  write a manifest (rows with `episode`, `arm`, `part`, `set`, `seed`; see `manifests/manifest_booth1344.json`).
- New task: change the action timeline in `gen_loop.py` (the `add(...)` calls) and the cuRobo grasp / retract goals.
- Keep the camera randomization (extrinsics + intrinsics of all three cameras). It was the most important item for transfer.
- Keep the action-delay randomization (0-3 control frames, `robot.action_delay` in `dr.py`): the real robot executes commands with
  a delay, and a policy trained without it sees a different dynamics.

## 2. Build the LeRobot dataset
`3_data_generation/make_lerobot.py` (run by `4_policy_training/pi05/build032.sbatch`) writes LeRobot v3 with the same features as the
real teleop data (`ref_info.json`): `observation.state` (42), `observation.eef`, `observation.leader`, `observation.control_mode`,
`action` (14, absolute joint targets, gripper 1 = open), three h264 videos, `next.done`, `next.success`. Task string:
"pick up the leg with the left/right arm". Sim and real data can therefore be mixed without conversion.

## 3. Norm stats
Compute them on exactly the samples you train on, after the training transforms (delta arm actions): `pi05/norm.py` (all frames,
config `pi05_yam_booth`) or `pi05/make_trim.py` (trimmed frames, `pi05_yam_booth_trim`). Copy them into an exported checkpoint
(`<ckpt>/assets/<asset_id>/norm_stats.json`); the server loads them from there.
ACT uses its own delta stats (`act/delta_stats.py`, run by `act_train.sbatch`).

## 4. Train
- **pi0.5 (openpi)**, `4_policy_training/pi05/yam_config.py`: arm joints as delta actions (relative to the state at the chunk start),
  grippers absolute and flipped to openpi's 1 = closed; action horizon 50 (1.67 s at 30 Hz); batch 256, 10k steps from `pi05_base`.
  Use `train_trim.sbatch` (config `pi05_yam_booth_trim`).
- **First-idle-frame trimming**: each generated episode starts with 15 static frames. A chunked policy trained on them learns that
  "do nothing" is a likely first chunk and can stall at the start. `make_trim.py` keeps frames from the last idle frame on and
  `OPENPI_KEEP_IDX` makes openpi sample only those; the dataset is not modified.
- **ACT (LeRobot)**, `4_policy_training/act/`: chunk 50, delta arm actions via `delta_patch.py`, batch 16, 100k steps.
- Frame cache (`extract.py`, `OPENPI_FRAME_CACHE`) removes video decoding from the training loop (needed to keep a B200 busy).
- Status: the released checkpoint `kyounginbaik/yam-pi05-booth-9999` was trained on the old y=0.34 data; booth032 + trimming and
  ACT on booth032 have not been trained/released yet.

## 5. Evaluate in sim
`4_policy_training/sim_eval/` ([commands](../4_policy_training/README.md#44-sim-evaluation-sim_eval)): nominal booth (default) for a
clean number, `DR=1` for robustness; `booth_eval32` (new placements) and `booth_replay16` (training scenes). Watch the videos,
not only the success rate (stalls at the start, jerks at chunk boundaries, near-misses).

## 6. Action chunking, chunk-boundary jumps, RTC
- The policy outputs 50-step chunks. `--n_action_steps 50` executes the whole chunk open loop and then re-queries; this is what
  the real deploy does.
- At a chunk boundary the new chunk can start away from where the previous one ended (a visible jump, especially when inference
  latency means the robot has already moved on). Options in `eval_pi05.py`:
  - `--exec_mode blend --blend_n N`: blend the overlap of consecutive chunks.
  - `--exec_mode rtc` with `SERVE_PY=serve_yam_rtc.py`: real-time chunking. The server inpaints the new chunk toward the still-pending
    part of the previous one, with the first `rtc_d` frames (inference delay) frozen.
  - `--sim_delay K` emulates K frames of inference latency in sim; test there before trying it on the robot.
- The real-robot server `5_sim_to_real/serve_real.py` has no RTC; blend/RTC are available in sim evaluation only.

## 7. Real robot
Follow [`5_sim_to_real/README.md`](../5_sim_to_real/README.md) (needs [i2rt_SRL](https://github.com/jellyho/i2rt_SRL) on the
workstation and NUC):
1. `run_server.sh left`: policy server (config must match the checkpoint).
2. `run_dryrun.sh left --n 20`: read-only; check the plots and `overlay_*.jpg` (first chunk drawn on the top camera) before moving the arm.
3. `run_deploy.sh left --rate 15`: start at half speed, with a hand on the leader buttons (`right.1` = fail + home).
