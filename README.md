# SRL_YAM: sim-to-real pipeline for the bimanual YAM booth

This repository rebuilds the SNU SRL bimanual YAM booth in Isaac Sim, generates demonstrations **only in simulation**
(cuRobo motion planning + domain randomization), trains policies on them (pi0.5 with openpi, ACT with LeRobot), evaluates
them closed-loop in sim, and runs them on the real robot through the lab's [`i2rt_SRL`](https://github.com/jellyho/i2rt_SRL) stack. The same scene, robot model and
identified gains can be used for RL. The five folders follow the steps of the lab talk "How to run your first sim-to-real policy?".

> If you find this pipeline useful, please cite [SimVLA](https://arxiv.org/abs/2610.11248) (BibTeX in [Citation](#citation)).

## Pipeline
```
1_sim_env  ->  2_system_id  ->  3_data_generation  ->  4_policy_training  ->  5_sim_to_real
booth +        replay real      cuRobo grasps +        pi0.5 (openpi) /       policy server ->
robot USD      trajectories,    domain randomization   ACT (LeRobot) +        dry run -> deploy
in Isaac Sim   fit joint PD     -> 1,000 demos         closed-loop sim eval   via i2rt_SRL
```

| Step | Folder | Main entry | Output |
|---|---|---|---|
| 1 Sim environment | [`1_sim_env/`](1_sim_env/README.md), [`assets/`](assets/README.md) | `build_sandbox.sh` (once), `setup_node.sh` (per node) | Isaac Sim 4.5 + Isaac Lab sandbox; booth + robot USD |
| 2 System ID | [`2_system_id/`](2_system_id/README.md) | `sysid.sbatch`, `post.sbatch` | `out/gains_final.json` (= `3_data_generation/gains_booth.json`, included) |
| 3 Data generation | [`3_data_generation/`](3_data_generation/README.md) | `cluster/gen032_step.sh`, `cluster/gen032.sbatch` | `$WORK/pickgen/episodes_booth032/ep*/` (3 mp4 + `lowdim.npz` + `episode.json`) |
| 4 Training + sim eval | [`4_policy_training/`](4_policy_training/README.md) | `pi05/build032.sbatch`, `pi05/train_trim.sbatch`, `act/act_train.sbatch`, `sim_eval/ev_pi.sh` | LeRobot dataset, pi0.5 / ACT checkpoints, eval videos |
| 5 Sim-to-real | [`5_sim_to_real/`](5_sim_to_real/README.md) | `run_server.sh`, `run_dryrun.sh`, `run_deploy.sh` | real-robot rollouts (LeRobot dataset) |

Practical guides: VLA / imitation learning -> [`docs/guide_vla.md`](docs/guide_vla.md); RL on the same scene -> [`docs/guide_rl.md`](docs/guide_rl.md).

## Requirements
Install each item only for the steps that need it. All machine-specific paths go in `paths.env` (copy of [`paths.env.example`](paths.env.example)).

| Software | Needed for | Notes |
|---|---|---|
| Isaac Sim 4.5 (`nvcr.io/nvidia/isaac-sim:4.5.0`) + Isaac Lab 2.x (`isaaclab` 0.39) as a singularity sandbox, with `1_sim_env/isaaclab_simvla` | steps 1-4 (anything that runs the sim) | built by `1_sim_env/build_sandbox.sh`; see [`1_sim_env/README.md`](1_sim_env/README.md) |
| conda Isaac Lab env with lerobot 0.4.2 (`ISAACLAB_PY`) | step 2 (system ID), ACT training/eval (step 4) | same Isaac Lab + `isaaclab_simvla`, outside the container |
| cuRobo, built from source for your GPU (`CUROBO_SRC`) | step 3 (and ACT jobs, which put it on `PYTHONPATH`) | not vendored; see [`3_data_generation/README.md`](3_data_generation/README.md#software) |
| LeRobot python env (`LEROBOT_PY`) | step 4 dataset build (`make_lerobot.py`) | lerobot 0.4.2 |
| openpi at commit `3e0325a` + `4_policy_training/pi05/openpi_patches/` (`OPENPI_DIR`, `OPENPI_PY`) | pi0.5 training, sim-eval server (step 4), real-robot server (step 5) | see [`4_policy_training/README.md`](4_policy_training/README.md#42-pi05-openpi) |
| lab repo [`i2rt_SRL`](https://github.com/jellyho/i2rt_SRL) + its python env, two YAM arms, NUC, RealSense D455 (top) + 2x D405 (wrists) | step 5 only | not vendored; see [`5_sim_to_real/README.md`](5_sim_to_real/README.md) |

The Slurm scripts (`*.sbatch`) are examples from our clusters; add your partition / GPU type.

## Quickstart
```bash
git clone <this repo> SRL_YAM && cd SRL_YAM
cp paths.env.example paths.env && $EDITOR paths.env      # all machine-specific paths
export SRL_YAM=$PWD && source paths.env                  # keep SRL_YAM exported when you submit Slurm jobs

# 1. sandbox (once), then unpack it on each compute node
cp -r 1_sim_env/isaaclab_simvla /path/to/IsaacLab/source/isaaclab/isaaclab/simvla
ISAACLAB_SRC=/path/to/IsaacLab bash 1_sim_env/build_sandbox.sh
bash 1_sim_env/setup_node.sh                             # prints SETUP_OK
# 2. optional: re-identify gains (result already included as 3_data_generation/gains_booth.json)
# 3. data: 8-episode smoke test, then the full 1,344-scene run (12 GPU array tasks)
SMOKE=1 bash 3_data_generation/cluster/gen032_step.sh
cd $SRL_YAM/3_data_generation/cluster && mkdir -p logs && sbatch gen032.sbatch
# 4. dataset + frame cache + idle-trim index + norm stats (CPU), then pi0.5 training (1 GPU)
cd $SRL_YAM/4_policy_training/pi05 && mkdir -p logs && sbatch build032.sbatch
sbatch train_trim.sbatch
# 5. on the robot workstation, three terminals in 5_sim_to_real/: policy server, read-only dry run, deploy at half speed
bash run_server.sh left
bash run_dryrun.sh left --n 20
bash run_deploy.sh left --rate 15
```

## Results
- Task: pick up a FurnitureBench chair leg lying on its side (mass 20-100 g, random position and yaw) with the left or right arm.
- Current data (`booth032`, arm mount y=0.32, grooved profiles): 1,344 scenes -> 1,280 successes -> 1,000 demos (500 left + 500 right), 30 Hz, three 640x480 cameras.
- Real robot: the released pi0.5 checkpoint, trained on the **older y=0.34 data** (`booth1000`), grasped and lifted the chair leg
  in its first real rollout (half speed, `--rate 15` = chunks executed at 15 Hz).
- Not done yet: pi0.5 trained on `booth032` with first-idle-frame trimming (`pi05_yam_booth_trim`) has no released checkpoint;
  ACT has not been trained on `booth032`.
- What mattered most: randomizing the extrinsics *and* intrinsics (pose, focal length, principal point) of every camera.

## Checkpoint
Private HF repo `kyounginbaik/yam-pi05-booth-9999` (bf16 params + norm stats; config `pi05_yam_booth`, step 9999). Ask for access, then:
```bash
huggingface-cli download kyounginbaik/yam-pi05-booth-9999 --local-dir ~/yam_serve/ckpt/yam-pi05-booth-9999
```
It was trained on the deprecated y=0.34 data. New training should use the y=0.32 data with trimming (`pi05_yam_booth_trim`).

## Booth geometry (important)
- The first-joint axis of each arm is 4 cm inside the workspace-side profile edge (y=0.28), so `YAM_MOUNT_Y=0.32` (booth frame).
- Arms 0.51 m apart, mount (rail) top 0.74 m, table top 0.70 m.
- Scene USD: `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda` (grooved / slot profiles).
- Data generated before the y=0.32 fix (mount at 0.34) has the arm bases misaligned with the profile and is deprecated.

## Repository layout
```
assets/              booth + robot USD/URDF, chair-leg mesh
1_sim_env/           sandbox build/setup, Isaac Sim launcher, isaaclab_simvla package, RL env skeleton
2_system_id/         systemid.py (from SimVLA), analysis, results in out/
3_data_generation/   gen_loop.py, dr.py, booth.py, manifests/, cluster/
4_policy_training/   pi05/ (openpi), act/ (LeRobot), sim_eval/
5_sim_to_real/       policy server, dry run, deploy, i2rt_SRL workstation config
docs/                guide_vla.md, guide_rl.md
```

## References
- SimVLA (data-generation and system-ID recipe): https://arxiv.org/abs/2610.11248 (project page: https://kyounginbaik.github.io/simvla/);
  system-ID script origin: https://github.com/kyounginbaik/SimVLA/blob/main/scripts/simvla/systemid.py
- Software used: cuRobo (https://github.com/NVlabs/curobo), openpi (https://github.com/Physical-Intelligence/openpi),
  LeRobot (https://github.com/huggingface/lerobot), i2rt_SRL (https://github.com/jellyho/i2rt_SRL; fork of https://github.com/i2rt-robotics/i2rt)
- Object: FurnitureBench chair leg (https://github.com/clvrai/furniture-bench)

Licenses and third-party sources: [`LICENSE`](LICENSE).

## Citation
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
