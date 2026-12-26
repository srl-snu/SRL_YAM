# Step 2: system identification (joint PD gains)

Replays recorded real-robot joint **commands** in 1,024 parallel sim envs, each with different arm PD gains, and keeps the gains
whose simulated joints best track the recorded **follower** joints. Procedure and code follow SimVLA
([arXiv:2610.11248](https://arxiv.org/abs/2610.11248); script origin:
https://github.com/kyounginbaik/SimVLA/blob/main/scripts/simvla/systemid.py), adapted to the bimanual YAM
(`yam_real2sim.py` registers `Real2Sim-v1-yam-joint`).

You can skip this step: the result is included (`out/gains_final.json`, identical to `3_data_generation/gains_booth.json`).

## Inputs (lab-internal)
Three real teleop trials (LeRobot v3, 30 Hz) under `$REAL_DATA/<task>/trial1/data/chunk-000/file-000.parquet`:
`aux_insertion_newproc` (1,117 frames), `drawer_opened` (1,987), `pickandplace_distractor_leftcuprightblock` (499).
They are not in this repo; ask the lab for access.

## Run
`sysid.sbatch` and `post.sbatch` use the conda Isaac Lab python (`ISAACLAB_PY`, set via `env.sh`); `run_videos.sh` uses the sandbox.
```bash
cd $SRL_YAM/2_system_id && mkdir -p logs out
sbatch sysid.sbatch        # 3 array tasks (one per trial): K in [3, 3000], damping ratio zeta in [0.2, 3]; 2,048 candidates per task, no command delay
sbatch post.sbatch         # analyze.py -> out/gains_<task>.json, out/gains_final.json, out/summary.json; then replay videos in videos/
bash run_videos.sh         # real-vs-sim replay videos with the arms at y=0.32 (YAM_ROBOT_DY=-0.02)
```
`analyze.py`: per task and per joint, rank candidates by tracking MSE over unsaturated steps, take the best 5 %, use the median
K / D; final gains = median over the three tasks (left and right arm separate).

## Outputs (included)
- `out/gains_final.json`: used by generation and evaluation (copied as `3_data_generation/gains_booth.json`).
- `out/gains_<task>.json`, `out/summary.json`, `out/sysid_<task>.json` (all surviving candidates, ~3.7 MB each).

## Notes
- Gains were identified with the plain-profile booth USD and the arm mount at the USD default (y=0.34); `run_videos.sh`
  re-checks them at y=0.32.
- Command delay is not identified here (`YAM_ACTION_DELAY=0`); it is randomized instead (0-3 frames) in step 3.
- `eval_batch.py` compares (gains, delay) configurations on all trials. `calibration/yam.json` describes the robot for `systemid.py`.
