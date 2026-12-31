# SRL_YAM: sim-to-real for the bimanual YAM booth

Isaac Sim replica of the SNU SRL YAM booth: generate demos in sim, train pi0.5 / ACT (or RL), deploy on the real robot via [i2rt_SRL](https://github.com/jellyho/i2rt_SRL).

## Pipeline

### 1. Sim environment — [`1_sim_env/`](1_sim_env/README.md), [`assets/`](assets/README.md)
Isaac Sim replica of the booth: steel profiles, two YAM arms 51 cm apart, first joint 4 cm from the profile edge (`YAM_MOUNT_Y=0.32`), D455 top + 2x D405 wrist cameras.

<img src="docs/media/sim_booth_scene.jpg" width="480">

### 2. System ID — [`2_system_id/`](2_system_id/README.md)
Replay real joint commands in 1,024 parallel envs and keep the PD gains that best track the real robot (follows SimVLA).

<img src="docs/media/system_id_real_vs_sim.gif" width="640">

### 3. Data generation — [`3_data_generation/`](3_data_generation/README.md)
cuRobo grasp planning + domain randomization (lighting, colors, camera pose/intrinsics, mass, friction, action delay). 1,344 scenes -> 1,280 successes -> 1,000 demos (500 left / 500 right).

**Dataset (public, LeRobot v3.0, 1.3 GB):** [kyounginbaik/yam-sim-pick-booth032](https://huggingface.co/datasets/kyounginbaik/yam-sim-pick-booth032)

<img src="docs/media/sim_demos_booth032.gif" width="640">

### 4. Policy training + sim eval — [`4_policy_training/`](4_policy_training/README.md)
pi0.5 (openpi) or ACT (LeRobot) on the LeRobot dataset; closed-loop eval in the same sim (released pi0.5 checkpoint + RTC: 16/16 sim eval episodes).

<img src="docs/media/sim_eval_pi05.gif" width="640">

### 5. Sim-to-real — [`5_sim_to_real/`](5_sim_to_real/README.md)
Policy server -> dry run (no robot commands, predicted path drawn on the camera image) -> deploy via [i2rt_SRL](https://github.com/jellyho/i2rt_SRL). First real rollout grasped and lifted the leg (half speed, shown 2x).

<img src="docs/media/real_rollout_pi05.gif" width="480">

### 6. State estimation — [`6_state_estimation/`](6_state_estimation/README.md)
Live object poses from the top + 2 wrist cameras during teleop, for state-based policies: [FoundationPose](https://github.com/NVlabs/FoundationPose) to initialize, then multi-camera tracking at 30 Hz. Left: top camera only, right: 3 cameras live (shown 8x). Code: calibration, tracker, live viewer and recorder.

<img src="docs/media/state_estimation_lamp_live.gif" width="640">

Guides: [VLA / imitation](docs/guide_vla.md) | [RL](docs/guide_rl.md)

## Requirements
| Software | Steps |
|---|---|
| Isaac Sim 4.5 + Isaac Lab 2.x sandbox (+ `1_sim_env/isaaclab_simvla`) | 1-4 |
| cuRobo, built from source | 3 |
| LeRobot 0.4.2 | 2, 4 |
| openpi `3e0325a` + `4_policy_training/pi05/openpi_patches/` | 4, 5 |
| [i2rt_SRL](https://github.com/jellyho/i2rt_SRL), 2 YAM arms, NUC, D455 + 2x D405 | 5, 6 |
| [FoundationPose](https://github.com/NVlabs/FoundationPose), FurnitureBench meshes, printed ChArUco board | 6 |

All paths: copy [`paths.env.example`](paths.env.example) to `paths.env`. `*.sbatch` files are Slurm examples; add your partition.

## Quickstart
```bash
cp paths.env.example paths.env && $EDITOR paths.env
export SRL_YAM=$PWD && source paths.env
# 1
cp -r 1_sim_env/isaaclab_simvla /path/to/IsaacLab/source/isaaclab/isaaclab/simvla
ISAACLAB_SRC=/path/to/IsaacLab bash 1_sim_env/build_sandbox.sh
bash 1_sim_env/setup_node.sh
# 3
SMOKE=1 bash 3_data_generation/cluster/gen032_step.sh
cd $SRL_YAM/3_data_generation/cluster && mkdir -p logs && sbatch gen032.sbatch
# 4
cd $SRL_YAM/4_policy_training/pi05 && mkdir -p logs && sbatch build032.sbatch && sbatch train_trim.sbatch
# 5 (robot workstation, 3 terminals, in 5_sim_to_real/)
bash run_server.sh left
bash run_dryrun.sh left --n 20
bash run_deploy.sh left --rate 15
```

## Status
- Task: chair leg on its side, 20-100 g, random pose; left or right arm.
- Data `booth032` (`YAM_MOUNT_Y=0.32`): 1,344 scenes -> 1,280 successes -> 1,000 episodes (500 L / 500 R), 30 Hz. [Download](https://huggingface.co/datasets/kyounginbaik/yam-sim-pick-booth032).
- Real robot: HF checkpoint `kyounginbaik/yam-pi05-booth-9999` (trained on older y=0.34 data) achieved the first real grasp+lift at half speed.

## Citation
```bibtex
@inproceedings{baik2027simvla,
  title={SimVLA: Zero-Shot Sim-to-Real VLA Learning for Mobile Manipulation},
  author={Kyoungin Baik and Youngwoon Lee},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2610.11248},
}
```
Licenses: [`LICENSE`](LICENSE).
