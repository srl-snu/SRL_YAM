# Step 2: system identification (joint PD gains)

Replay real joint commands in 1,024 parallel envs with different PD gains; keep gains that best track the real joints. Follows SimVLA.

![system ID: real vs sim](../docs/media/system_id_real_vs_sim.gif)

Optional: result is included (`out/gains_final.json` = `3_data_generation/gains_booth.json`).

## Input
- 3 real teleop trials (LeRobot v3, 30 Hz) at `$REAL_DATA/<task>/trial1/...` (lab-internal).

## Run
```bash
cd $SRL_YAM/2_system_id && mkdir -p logs out
sbatch sysid.sbatch     # 3 tasks; K in [3, 3000], zeta in [0.2, 3]
sbatch post.sbatch      # analyze.py -> out/gains_final.json, out/summary.json
bash run_videos.sh      # real-vs-sim replay videos at y=0.32
```
- Uses `ISAACLAB_PY` (via `env.sh`); `run_videos.sh` uses the sandbox.
- Gains: median K/D of the best 5 % per joint, then median over tasks.
- Command delay not identified; randomized 0-3 frames in step 3.

## Outputs
| File | Content |
|---|---|
| `out/gains_final.json` | final gains |
| `out/gains_<task>.json`, `out/sysid_<task>.json` | per-task gains, candidates |
| `out/summary.json` | summary |
