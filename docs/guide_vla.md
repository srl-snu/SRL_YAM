# Guide: VLA / imitation learning with this pipeline

End-to-end: demos in sim -> LeRobot dataset -> pi0.5 (openpi) or ACT (LeRobot) -> sim evaluation -> real robot.

## 1. Collect demonstrations in sim
- Use step 3 as is for the chair leg (`3_data_generation/README.md`). For a new object add its USD under `assets/objects/usd/<name>.usda`,
  the visual mesh under `assets/objects/build/<set>/<name>/urdf/slot0.obj`, an entry in `library_extra.json` (resting poses: quaternion,
  height, width) and in `graspable_objects.json`, and write a manifest (`episode`, `arm`, `part`, `seed` per row).
- For a different task, the place to change is the action timeline in `gen_loop.py` (`add(...)` calls) and the cuRobo goal set.
- Keep the camera randomization (extrinsics + intrinsics of all three cameras). It was the single most important item for transfer.
- Always generate at `YAM_MOUNT_Y=0.32` with the slot booth (defaults).

## 2. Build the LeRobot dataset
`make_lerobot.py` writes LeRobot v3 with the same features as the real hitl data (`ref_info.json`): `observation.state` (42),
`observation.eef`, `observation.leader`, `observation.control_mode`, `action` (14), three h264 videos, `next.done`, `next.success`.
The task string is "pick up the leg with the left/right arm". Mixing sim and real data therefore needs no conversion.

## 3. Train
- **pi0.5 (openpi)**: `4_policy_training/pi05/yam_config.py`. Key choices: arm joints as delta actions (relative to the state at the
  chunk start), grippers absolute; gripper flipped to openpi's 1=closed; action horizon 50 (1.67 s at 30 Hz); batch 256, 10k steps
  from `pi05_base`.
- **Norm stats** must be computed on exactly the samples you train on, after the delta transform: `norm.py` (all frames) or
  `make_trim.py` (trimmed frames). Copy them into the exported checkpoint (`assets/<asset_id>/norm_stats.json`).
- **First-frame idle trimming**: generated episodes start with 15 static frames; train with `pi05_yam_booth_trim` +
  `OPENPI_KEEP_IDX` (see `4_policy_training/README.md`).
- **ACT (LeRobot)**: `4_policy_training/act/` — chunk 50, delta arm actions via `delta_patch.py`, batch 16, 100k steps.
- Frame cache (`extract.py`, `OPENPI_FRAME_CACHE`) removes video decoding from the training loop (needed to keep a B200 busy).

## 4. Evaluate in sim
`4_policy_training/sim_eval/`: nominal booth (`DR_BOOTH_NOMINAL=1`, default) for a clean number, `DR=1` for robustness, both on
`booth_eval32` (new placements) and `booth_replay16` (training scenes). Look at the videos, not only the success rate.

## 5. Chunk execution and RTC
- `--n_action_steps 50`: execute the whole chunk open loop, then re-query (what the real deploy does at `--rate 15`).
- `--exec_mode blend`: blend the overlap of consecutive chunks; `--exec_mode rtc` with `serve_yam_rtc.py`: real-time chunking — the
  server inpaints the new chunk toward the still-pending part of the previous one, with `rtc_d` frames of inference delay frozen.
  Use `--sim_delay` to emulate inference latency in sim before trying it on the robot.

## 6. Real robot
`5_sim_to_real/README.md`: policy server -> dry run (read-only, overlays the first chunk on the top camera) -> deploy at half speed first.
