# Guide: RL on the same scene

> Status: `1_sim_env/rl_skeleton/yam_pick_rl_env_cfg.py` is an untested skeleton (never run or trained). Expect to debug it.

## Where things live
| Need | File |
|---|---|
| booth USD | `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda` |
| robot cfg, delayed action | `3_data_generation/yam_real2sim.py` |
| booth frame, `YAM_MOUNT_Y` | `3_data_generation/booth.py` |
| PD gains | `3_data_generation/gains_booth.json` |
| randomization | `3_data_generation/dr.py` |
| object | `assets/objects/usd/fb_chair__leg1.usda`, `3_data_generation/library_extra.json` |
| cameras | `gen_loop.py` (`cam_cfg`), `booth.py` (`TOP_K`), `topcam_booth.json` |

## Skeleton
| Part | Content |
|---|---|
| Scene | booth, robot (identified gains, y=0.32), chair leg; `YAM_RL_ARM=left\|right`; 256 envs, 11 s |
| Action | 16-D joint targets (jaw7 = jaw8 = g); plain, not delayed |
| Obs | joint pos/vel, object pos (privileged), last action; no cameras |
| Reward | reach exp(-10 d) x1, lift > 5 cm x5, action rate x-0.01 |
| Reset | object pose, mass 20-100 g, joint noise +-0.15 rad |
| Done | time-out; `gym.register` commented out |

## Match the real robot
- Action: 14-D joint targets `[L j1-6, L g, R j1-6, R g]`, grippers 0=closed 1=open.
- Rate: 30 Hz (physics 120 Hz, decimation 4).
- Obs: 42-D proprio, optionally 3 RGB cameras (640x480).
- Privileged teacher is fine; distill to proprio/cameras for the robot.

## Sim-to-real tips
- Gains from `gains_booth.json`, randomized x N(1, 0.15).
- Command delay 0-3 steps: use `DelayedJointPositionActionCfg` from `yam_real2sim.py`.
- With images: randomize camera extrinsics and intrinsics.
- Keep `YAM_MOUNT_Y=0.32`.
- Residual RL on pi0.5: query the policy server as in `4_policy_training/sim_eval/eval_pi05.py`.

## Run
```bash
source $SRL_YAM/paths.env && bash $SRL_YAM/1_sim_env/setup_node.sh
EXTRA_ENV=YAM_BOOTH=1,YAM_SNU_ROOT=$YAM_ASSETS,PYTHONPATH=$SRL_YAM/3_data_generation:$SRL_YAM/2_system_id:$SRL_YAM/1_sim_env/rl_skeleton \
  bash $SRL_YAM/1_sim_env/isaac_run.sh $SRL_YAM <your_train_script.py> --headless
```
- In the script: start `AppLauncher`, then `ManagerBasedRLEnv(cfg=YamPickRLEnvCfg())`.
- Wrap with `isaaclab_rl` (rsl_rl / skrl / rl_games not installed).
