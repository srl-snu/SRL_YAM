# Step 3: data generation (cuRobo + domain randomization)

The data-generation pipeline (cuRobo motion planning for scripted grasps, plus domain randomization including
**camera extrinsic + intrinsic perturbation**) follows **SimVLA** ([arXiv:2610.11248](https://arxiv.org/abs/2610.11248),
project page https://kyounginbaik.github.io/simvla/). Randomization ranges start from SimVLA Table 5 and are widened around
the measured booth (`dr.py`, `DR_BOOTH=1`).

If you find this pipeline useful, please cite SimVLA:
```bibtex
@inproceedings{baik2027simvla,
  title={SimVLA: Zero-Shot Sim-to-Real VLA Learning for Mobile Manipulation},
  author={Kyoungin Baik and Youngwoon Lee},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2610.11248},
}
```

## Valid data: `booth032` only
- **Use only the latest `booth032` data**: arm mount at y=0.32 (matches the real rig) and the grooved (slot) profile booth
  `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda`.
- Task: FurnitureBench chair leg lying on its side, mass 20-100 g, random position on the active arm's side, random yaw.
- 1,344 scenes (`manifests/manifest_booth1344.json`) -> 1,280 successes -> 1,000 episodes used (500 left + 500 right).
- **Deprecated:** all data generated before the y=0.32 fix (`booth1000` at y=0.34, and the earlier single / none / novis sets)
  has the arm bases misaligned with the booth profile. Do not use it. (The released pi0.5 checkpoint was trained on `booth1000`;
  see the top-level [README](../README.md#checkpoint).)

## What one episode is
Per env: draw randomization -> settle -> cuRobo `plan_grasp` on the object's convex hull -> execute at 30 Hz with a randomized
command delay -> record.
- Grasp candidates: grasp across the cross-section where the 22 mm finger pads close; 12 directions (15° steps), the 6 narrowest
  that fit the jaws, x 2 flips; lift height 15 cm, falling back to 10 then 6 cm if the retract cannot be planned.
- Timeline: **15 idle frames** (nothing moves), approach (gripper opens over its first 15 frames), 10 frames open at the grasp,
  close over 15 frames + 10 frames closed, lift, 25 frames hold.
- Success = object lifted > 5 cm.

## Randomization
With `DR_BOOTH=1`, drawn per episode and logged in `episode.json["dr"]`:

| Group | Items |
|---|---|
| cameras (most important) | top camera position N(0, 4 cm), rotation U(±7°), focal ×U(0.90, 1.10), principal point U(±15 px); wrist cameras mount N(0, 8 mm), U(±6°), focal ×U(0.93, 1.07), principal point U(±12 px); colour pipeline: white balance around the real booth cast, per-camera gain, exposure U(±0.3 EV), sensor noise |
| lighting | ceiling rect light 4000·2^U(-2,2), dome 400·2^U(-2,2), colour temperature 2700-9000 K, tint, position ±25 cm, tilt 30±15° |
| materials | table (booth wood / woods / greys / random), profiles silver or black, white-board grey level, object near-black, roughness |
| object | mass U(20, 100) g, friction, restitution, COM offset, scale N(1, 0.07) clipped to fit the jaws, xy from `placement_region_booth.json`, yaw U(0, 360°) |
| robot | PD gains ×N(1, 0.15) around `gains_booth.json`, pad friction, initial joint noise U(±0.15) rad, command delay 0-3 frames |

Spawn-time items (object scale, camera intrinsics, wrist mount) stay fixed across the rounds of one process (`--rounds`).
`DR_BOOTH_NOMINAL=1` (with `DR_BOOTH=1`) turns every randomization off (evaluation in the nominal booth).

## Software
Isaac Sim 4.5 sandbox from step 1, plus **cuRobo** (https://github.com/NVlabs/curobo) built from source (not vendored; NVIDIA
license). Build it with the sandbox python so the CUDA extensions match its torch (the checkout must be inside `SING_BINDS`):
```bash
git clone https://github.com/NVlabs/curobo /path/to/curobo
singularity exec --writable --nv -B <each SING_BINDS dir> $ISAAC_LOCAL/isaac bash -c \
  'cd /path/to/curobo && TORCH_CUDA_ARCH_LIST="8.6;8.9" /isaac-sim/python.sh -m pip install -e . --no-build-isolation'   # we used sm_86 / sm_89
```
Then set in `paths.env`: `CUROBO_SRC=/path/to/curobo/src` (put on `PYTHONPATH`), `GEN_DEPS` (filled by `build_sandbox.sh` from
`1_sim_env/gen_deps_requirements.txt`), and `CU12RT_LIB` if cuRobo needs the CUDA 12 runtime (else leave empty).

## Run
```bash
export SRL_YAM=/path/to/SRL_YAM; source $SRL_YAM/paths.env; cd $SRL_YAM
bash 3_data_generation/render_curobo_yml.sh               # writes yam_ultra_linear_cluster.yml with your asset path (gen032_step.sh does this if missing)
SMOKE=1 bash 3_data_generation/cluster/gen032_step.sh      # 8 episodes -> $WORK/pickgen/episodes_booth032_smoke
K=0 bash 3_data_generation/cluster/gen032_step.sh          # chunk K = 0..11: rows [112K, 112K+112) of manifest_booth1344 (28 envs x 4 rounds)
cd 3_data_generation/cluster && mkdir -p logs && sbatch gen032.sbatch   # all 12 chunks as a Slurm array (one 48 GB-class GPU each; we used L40S)
```
Each chunk is claimed once via `$WORK/pickgen/claims/k<K>`; delete that directory to re-run a chunk. Logs and a per-chunk summary
(`BATCH_DONE` line, traceback count) go to `$WORK/pickgen/logs/`.

Env vars read by `gen_loop.py` / `booth.py` / `dr.py` (set by `gen032_step.sh`): `YAM_BOOTH=1` (booth scene), `DR_BOOTH=1`
(booth randomization), `YAM_MOUNT_Y` (default 0.32), `YAM_STATION_USD` (default: slot booth), `YAM_TOPCAM_JSON`, `YAM_SNU_ROOT`
(assets), `YAM_DEPS_FIRST`, `GEN_X264_PRESET` (e.g. `veryfast`), `GEN_POST_GPU=1` (colour pipeline on the GPU), `GEN_VIDEO_Q`.

## Outputs
`$WORK/pickgen/episodes_booth032/ep<id>/`:
- `agentview.mp4`, `wrist_left.mp4`, `wrist_right.mp4` (640x480, 30 fps)
- `lowdim.npz`: `observation.state` (42 = per arm [q6, g, qd6, gd, tau6, tau_g]), `observation.eef`, `observation.leader`,
  `observation.control_mode`, `action` (14 = [L j1-6, L g, R j1-6, R g], absolute joint targets, gripper 1 = open, 0 = closed), `obj_z`
- `episode.json`: success, lift, randomization draw, grasp plan

Failed plans are written as `ep<id>_failed_plan.json`. Convert to a LeRobot dataset with `make_lerobot.py` (step 4).

## Files
| File | Purpose |
|---|---|
| `gen_loop.py` | generator (scene, cameras, cuRobo grasp planning, timeline, recording) |
| `dr.py`, `booth.py` | randomization; booth placement, mount y, top camera, white balance |
| `yam_real2sim.py` | robot cfg (also needs `2_system_id/real2sim_mdp` on `PYTHONPATH`) |
| `gains_booth.json`, `topcam_booth.json`, `wb_center.json`, `placement_region*.json` | identified gains, fitted top camera, white balance, placement grid |
| `graspable_objects.json`, `library_extra.json` | object list and resting poses (chair leg only) |
| `manifests/` | `booth1344` (training), `booth_smoke8`, `booth_eval32` (32 new placements), `booth_replay16` (first 16 training scenes) |
| `make_lerobot.py`, `ref_info.json` | episodes -> LeRobot v3 with the same features as the real teleop data |
| `yam_ultra_linear_cluster.yml.in`, `render_curobo_yml.sh` | cuRobo robot description template |
| `eval_pi05.py`, `eval_act.py` | symlinks to `4_policy_training/sim_eval/` (they run from this folder) |
