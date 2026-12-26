# Guide: VLA / imitation learning

Sim demos -> LeRobot dataset -> pi0.5 or ACT -> sim eval -> dry run -> robot. Commands: step READMEs.

## 1. Data
- Run [step 3](../3_data_generation/README.md) as is; use only `booth032` (`YAM_MOUNT_Y=0.32`).
- Or skip generation: download [kyounginbaik/yam-sim-pick-booth032](https://huggingface.co/datasets/kyounginbaik/yam-sim-pick-booth032) (1,000 episodes, LeRobot v3.0).
- Keep camera extrinsic + intrinsic randomization (most important for transfer).
- Keep command-delay randomization (0-3 frames).

New object:
- USD: `assets/objects/usd/<name>.usda`
- Mesh: `assets/objects/build/<set>/<name>/urdf/slot0.obj`
- Entries in `3_data_generation/library_extra.json` and `graspable_objects.json`
- Manifest like `3_data_generation/manifests/manifest_booth1344.json`

New task: edit the timeline (`add(...)`) and cuRobo goals in `gen_loop.py`.

## 2. Dataset
- `make_lerobot.py` (via `pi05/build032.sbatch`) writes LeRobot v3 with the same features as real teleop data.
- 14-D joint targets, grippers 0=closed 1=open, 30 Hz; sim and real data mix directly.
- Prompt: "pick up the leg with the left/right arm".

## 3. Train
| | pi0.5 (openpi) | ACT (LeRobot) |
|---|---|---|
| Entry | `pi05/train_trim.sbatch` | `act/act_train.sbatch` |
| Chunk | 50 | 50 |
| Actions | delta arm, abs gripper | delta arm, abs gripper |
| Batch / steps | 256 / 10k | 16 / 100k |
| Norm stats | `make_trim.py` / `norm.py` | `delta_stats.py` |

- Trim the 15 idle start frames (`pi05_yam_booth_trim`), else the policy can stall.
- Copy norm stats into exported checkpoints (`<ckpt>/assets/<asset_id>/`).
- Status: HF `kyounginbaik/yam-pi05-booth-9999` is y=0.34 data; no booth032/trimmed checkpoint yet; ACT not yet trained on booth032.

## 4. Sim eval
- [Commands](../4_policy_training/README.md#44-sim-evaluation): `booth_eval32` (new), `booth_replay16` (train), `DR=1` for robustness.
- Watch videos: start stalls, chunk-boundary jumps.

## 5. Chunk execution
| Mode | Flag |
|---|---|
| open loop (as on robot) | `--n_action_steps 50` |
| blend overlap | `--exec_mode blend --blend_n N` |
| RTC | `--exec_mode rtc` + `SERVE_PY=serve_yam_rtc.py` |
| emulate latency | `--sim_delay K` |

- Real server `serve_real.py` has no RTC.

## 6. Robot
See [step 5](../5_sim_to_real/README.md) ([i2rt_SRL](https://github.com/jellyho/i2rt_SRL)):
1. `run_server.sh left`
2. `run_dryrun.sh left --n 20` (check `overlay_*.jpg`)
3. `run_deploy.sh left --rate 15` (hand on `right.1` = fail + home)
