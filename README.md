# SRL_YAM — sim-to-real pipeline for the bimanual YAM booth

This repository rebuilds the SNU SRL bimanual YAM booth in Isaac Sim, generates demonstrations **only in simulation**,
trains policies on them (pi0.5 via openpi, ACT via LeRobot), evaluates them in sim, and deploys them on the real robot
through the lab's `i2rt_SRL` stack. It follows the five steps of the lab talk "How to run your first sim-to-real policy?".

> If you find this pipeline useful, please cite [SimVLA](https://arxiv.org/abs/2610.11248) (see [Citation](#citation)).

```
 1_sim_env          2_system_id             3_data_generation               4_policy_training             5_sim_to_real
 booth + robot  ->  replay real trajectories -> cuRobo planning + domain  ->  pi0.5 (openpi) / ACT (lerobot) -> run on the real
 USD in Isaac Lab   to identify joint PD gains   randomization: 1,344 scenes      + closed-loop sim evaluation     robot via i2rt_SRL
                                                 -> 1,000 demos
```

## Results
- Task: pick up a FurnitureBench chair leg lying on its side (mass 20-100 g, random position and yaw) with the left or right arm.
- Data: 1,344 generated scenes -> 1,280 successful -> 1,000 demos (500 left + 500 right), 30 Hz, three 640x480 cameras.
- pi0.5: batch 256, 10k steps. **The first real-robot rollout grasped and lifted the chair leg (at half speed, `--rate 15`).**
- What mattered most: randomizing the extrinsics *and* intrinsics (pose, focal length, principal point) of every camera.

## Quickstart
```bash
git clone <this repo> SRL_YAM && cd SRL_YAM
cp paths.env.example paths.env && $EDITOR paths.env    # all machine-specific paths live here
export SRL_YAM=$PWD && source paths.env
bash 1_sim_env/setup_node.sh                            # 1. unpack the Isaac Sim 4.5 sandbox (1_sim_env/README.md)
sbatch 2_system_id/sysid.sbatch                         # 2. optional: re-identify gains (result already in 3_data_generation/gains_booth.json)
SMOKE=1 bash 3_data_generation/cluster/gen032_step.sh   # 3. 8-episode smoke test; full run: sbatch 3_data_generation/cluster/gen032.sbatch
sbatch 4_policy_training/pi05/build032.sbatch           # 4. LeRobot dataset + frame cache + idle-trim index + norm stats
sbatch 4_policy_training/pi05/train_trim.sbatch         #    pi0.5 training (ACT: 4_policy_training/act/)
bash 5_sim_to_real/run_server.sh left                   # 5. policy server -> run_dryrun.sh left -> run_deploy.sh left --rate 15
```
Every step folder has a README with the required software, inputs/outputs and exact commands.

| Step | Folder | Input | Output |
|---|---|---|---|
| 1 | `1_sim_env/`, `assets/` | booth measurements, i2rt meshes | Isaac Lab scene (USD), sandbox |
| 2 | `2_system_id/` | 3 real-robot LeRobot episodes (lab-internal) | `out/gains_final.json` (= `gains_booth.json`) |
| 3 | `3_data_generation/` | scene, gains, manifest | `episodes_booth032/ep*/` (3 mp4 + `lowdim.npz` + `episode.json`) |
| 4 | `4_policy_training/` | LeRobot dataset | pi0.5 / ACT checkpoints, sim evaluation videos |
| 5 | `5_sim_to_real/` | checkpoint, i2rt_SRL, NUC calibration | real-robot rollouts, evaluation dataset |

Guides: VLA / imitation learning -> [`docs/guide_vla.md`](docs/guide_vla.md); RL on the same scene -> [`docs/guide_rl.md`](docs/guide_rl.md).

## Requirements
- Isaac Sim 4.5 + Isaac Lab 2.x (`isaaclab` 0.39) as a singularity sandbox, plus `1_sim_env/isaaclab_simvla`
- cuRobo, built from source for your GPU (not vendored)
- openpi + `4_policy_training/pi05/openpi_patches` (pi0.5); LeRobot (datasets, ACT)
- Real robot: the lab's `i2rt_SRL` repo, two YAM arms + NUC + RealSense D455 (top) and two D405 (wrists)

## Checkpoint
Private HF repo `kyounginbaik/yam-pi05-booth-9999` (bf16 params + norm stats); you need to be granted access.
```bash
huggingface-cli download kyounginbaik/yam-pi05-booth-9999 --local-dir ~/yam_serve/ckpt/yam-pi05-booth-9999
```
Note: this checkpoint (config `pi05_yam_booth`, step 9999) was trained on the earlier booth1000 data (arm mount y=0.34).
The recommended recipe now is the y=0.32 data with first-idle-segment trimming (`pi05_yam_booth_trim`).

## Booth geometry (important)
- First-joint axis of each arm is 4 cm inside the workspace-side profile edge (y=0.28) -> `YAM_MOUNT_Y=0.32` (booth frame).
- Arm spacing 51 cm, mount (rail) top 0.74 m, table top 0.70 m.
- Scene USD: `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda` (grooved / slot profiles).
- Data generated before the y=0.32 fix (mount at 0.34) has the arm bases misaligned with the profile and is deprecated.

## Layout
```
assets/              booth + robot USD/URDF, chair-leg mesh (assets/README.md)
1_sim_env/           sandbox setup, Isaac Sim launcher, isaaclab_simvla package, RL env skeleton
2_system_id/         systemid.py (from SimVLA), results in out/
3_data_generation/   gen_loop.py, dr.py, booth.py, manifests/, cluster/
4_policy_training/   pi05/ (openpi), act/ (lerobot), sim_eval/
5_sim_to_real/       policy server, dry run, deploy, i2rt_SRL workstation config
docs/                guide_vla.md, guide_rl.md
```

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

## References
- SimVLA: https://arxiv.org/abs/2610.11248 (project page: https://kyounginbaik.github.io/simvla/)
- System-ID script origin: https://github.com/kyounginbaik/SimVLA/blob/main/scripts/simvla/systemid.py
- cuRobo: https://curobo.org, https://github.com/NVlabs/curobo
- RoboTwin 2.0: https://arxiv.org/abs/2506.18088
- InternVLA-A1: https://github.com/InternRobotics/InternVLA-A1
- MolmoBot: https://allenai.org/blog/molmobot
- Automatic Domain Randomization (OpenAI, "Solving Rubik's Cube with a Robot Hand"): https://arxiv.org/abs/1910.07113
- openpi: https://github.com/Physical-Intelligence/openpi; LeRobot: https://github.com/huggingface/lerobot
- FurnitureBench: https://github.com/clvrai/furniture-bench; i2rt: https://github.com/i2rt-robotics/i2rt

Licenses and third-party sources: [`LICENSE`](LICENSE).
