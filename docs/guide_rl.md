# Guide: RL on the same scene

There is **no trained RL environment in this repo yet**. What exists: the exact scene, robot, identified gains and randomization
used for data generation, and a manager-based env **skeleton** (`1_sim_env/rl_skeleton/yam_pick_rl_env_cfg.py`) that uses only
Isaac Lab APIs present in the sandbox (`isaaclab` 0.39). It has not been trained or run end-to-end — treat it as a starting point.

## Where things live
| Need | File |
|---|---|
| booth USD (slot profiles) | `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda` |
| robot articulation + actuators (`YAM_BIMANUAL_CFG`) | `3_data_generation/yam_real2sim.py` |
| booth -> sim frame, mount y, top camera, table height, cuRobo obstacles | `3_data_generation/booth.py` |
| identified PD gains | `3_data_generation/gains_booth.json` (apply like `gen_loop.py`, lines after `g = json.load(open(a.gains))`) |
| randomization ranges | `3_data_generation/dr.py` (`DR_BOOTH` block) |
| object + resting poses | `assets/objects/usd/fb_chair__leg1.usda`, `3_data_generation/library_extra.json` |
| camera configs (D405 intrinsics, wrist mount, fitted top camera) | `yam_real2sim.py`, `gen_loop.py` (`cam_cfg`, `WR_POS/WR_ROT`), `topcam_booth.json` |

## Spaces that match the real robot
- **Action**: 14-D absolute joint-position targets `[L j1-6, L g, R j1-6, R g]`, gripper g in [0, 1] with **0 = closed, 1 = open**
  (sim jaws: `joint7 = joint8 = g * 0.0475 m`). The skeleton uses the 16-D form of `yam_real2sim.ActionsCfg` (g repeated for both jaws).
  For RL, consider delta targets with a per-step clip, then convert to absolute targets for the robot.
- **Control rate**: 30 Hz (physics 120 Hz, decimation 4). The real deploy can also run at 15 Hz.
- **Observation**: proprio `observation.state` layout (per arm q6, g, qd6, gd, tau6, tau_g) and/or three 640x480 RGB cameras
  (`agentview`, `wrist_left`, `wrist_right`; add `TiledCameraCfg` sensors as in `gen_loop.py` and `mdp.image` terms). Privileged
  object pose is fine for a teacher; distil to cameras/proprio for the robot.

## Reward ideas (chair-leg pick)
Reach: `exp(-k * |eef - object|)`; grasp: both pads in contact / gripper closed with object between the tips; lift: object height
above rest (success = +5 cm as in `gen_loop.py`); penalties: action rate, joint limits, contact with the booth, idle arm motion.

## Sim-to-real tips (what worked for the VLA)
- Use the identified gains (`gains_booth.json`) and randomize them ×N(1, 0.15).
- Randomize the command delay 0-3 control steps (`DelayedJointPositionAction` in `yam_real2sim.py` implements per-env delay).
- Randomize camera extrinsics and intrinsics if the policy sees images — the most important item for us.
- Object mass 20-100 g, friction, initial joint noise ±0.15 rad (see `dr.py`).
- Keep the mount at y=0.32; older 0.34 setups put the arm bases off the profile.
- **Residual RL on top of a VLA**: run the pi0.5 policy (step 4 server) as the base action and learn a small residual on joint targets
  in this env; the sim eval scripts already show how to query the policy server from inside Isaac (`eval_pi05.py`).

## Using the skeleton
```bash
EXTRA_ENV=YAM_BOOTH=1,PYTHONPATH=$SRL_YAM/3_data_generation:$SRL_YAM/2_system_id:$SRL_YAM/1_sim_env/rl_skeleton \
  bash 1_sim_env/isaac_run.sh $SRL_YAM <your_train_script.py>
```
Import `YamPickRLEnvCfg`, create `isaaclab.envs.ManagerBasedRLEnv(cfg=YamPickRLEnvCfg())`, and wrap it for your RL library
(e.g. `isaaclab_rl` wrappers for rsl_rl / skrl / rl_games installed in the sandbox).
