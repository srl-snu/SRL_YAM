# Guide: RL on the same scene

> **Status: there is no working RL environment yet.** `1_sim_env/rl_skeleton/yam_pick_rl_env_cfg.py` is a manager-based Isaac Lab
> env **skeleton** that has **not been run or trained**. It uses only Isaac Lab APIs present in the sandbox (`isaaclab` 0.39) and
> reuses the scene, robot, gains and randomization of data generation, but expect to debug it. Its reward terms are illustrative.

## Where things live
| Need | File |
|---|---|
| booth USD (slot profiles) | `assets/isaaclab_assets/YAM_SNU_current_booth_slot.usda` |
| robot articulation + actuators (`YAM_BIMANUAL_CFG`), `ARM_JOINTS`, `GRIP_STROKE`, delayed action | `3_data_generation/yam_real2sim.py` |
| booth -> sim frame, mount y (`YAM_MOUNT_Y`), arm bases, top camera, table height | `3_data_generation/booth.py` |
| identified PD gains | `3_data_generation/gains_booth.json` (applied as in `gen_loop.py` after `g = json.load(open(a.gains))`, and in the skeleton) |
| randomization ranges | `3_data_generation/dr.py` (`DR_BOOTH` block); table in [`3_data_generation/README.md`](../3_data_generation/README.md#randomization) |
| object + resting poses | `assets/objects/usd/fb_chair__leg1.usda`, `3_data_generation/library_extra.json` |
| cameras (D405 intrinsics, wrist mount, fitted top camera) | `gen_loop.py` (`cam_cfg`, `WR_POS`, `WR_ROT`), `booth.py` (`TOP_K`), `topcam_booth.json` |

## What the skeleton contains
- Scene: booth USD, robot with identified gains at the y=0.32 mount, dome light, chair leg lying on its side next to the active arm
  (`YAM_RL_ARM=left|right`, default left). 256 envs, episode 11 s (~330 frames, like sim eval).
- Actions: 16-D absolute joint-position targets (4 `JointPositionActionCfg` terms): `[L j1-6, L jaw7, L jaw8, R j1-6, R jaw7, R jaw8]`;
  each jaw takes g in [0, 1] scaled by `GRIP_STROKE`. A 14-D real-robot action maps to it by repeating g for both jaws.
  Note: it uses the plain `JointPositionActionCfg`, **not** the delayed action of `yam_real2sim.py`.
- Observations (`policy` group, concatenated): joint positions, relative joint velocities, object position (privileged), last action.
  No cameras.
- Rewards: `reach` = exp(-10 · |eef - object|) (weight 1), `lift` = 1 if lifted > 5 cm (weight 5), action rate L2 (weight -0.01).
- Events on reset: scene reset, object pose x ±8 cm, y ±6 cm, yaw 360°, mass 20-100 g, arm joint offset ±0.15 rad.
- Termination: time-out only. A `gym.register` call is included but commented out.

## Spaces that match the real robot
Design your env so the policy's interface matches what `5_sim_to_real` can run:
- **Action**: 14-D absolute joint-position targets `[L j1-6, L g, R j1-6, R g]`, gripper g in [0, 1] with **0 = closed, 1 = open**
  (sim jaws: `joint7 = joint8 = g * 0.0475 m`). For RL, delta targets with a per-step clip are often easier; convert to absolute
  targets before sending them to the robot.
- **Control rate**: 30 Hz (physics 120 Hz, decimation 4). The real deploy can also run slower (`--rate 15`).
- **Observation**: either proprio only (the real `observation.state` is 42-D: per arm q6, g, qd6, gd, tau6, tau_g) or proprio + three
  640x480 RGB cameras (`agentview`, `wrist_left`, `wrist_right`; add `TiledCameraCfg` sensors as in `gen_loop.py` and `mdp.image`
  terms). Privileged object pose is fine for a teacher; distil to cameras / proprio for the robot.

## Reward ideas (chair-leg pick)
Reach: `exp(-k * |eef - object|)`; grasp: both pads in contact, or gripper closed with the object between the tips; lift: object
height above rest (success = +5 cm as in `gen_loop.py`); penalties: action rate, joint limits, contact with the booth, motion of the
idle arm.

## Sim-to-real tips (what worked for the VLA)
- Use the identified gains (`gains_booth.json`) and randomize them ×N(1, 0.15).
- Randomize the command delay over 0-3 control steps: swap the skeleton's action terms for `DelayedJointPositionActionCfg` from
  `yam_real2sim.py` (per-env delay; `YAM_ACTION_DELAY_MAX` / `YAM_ACTION_DELAY` control it).
- If the policy sees images, randomize camera extrinsics **and** intrinsics; this was the most important item for us.
- Object mass 20-100 g, friction, initial joint noise ±0.15 rad (see `dr.py`).
- Keep the mount at y=0.32; the old 0.34 setup put the arm bases off the profile.
- **Residual RL on top of a VLA**: use the pi0.5 policy (step 4 policy server) as the base action and learn a small residual on the
  joint targets in this env; `4_policy_training/sim_eval/eval_pi05.py` shows how to query the policy server from inside Isaac Sim.

## Running the skeleton
```bash
source $SRL_YAM/paths.env && bash $SRL_YAM/1_sim_env/setup_node.sh
EXTRA_ENV=YAM_BOOTH=1,YAM_SNU_ROOT=$YAM_ASSETS,PYTHONPATH=$SRL_YAM/3_data_generation:$SRL_YAM/2_system_id:$SRL_YAM/1_sim_env/rl_skeleton \
  bash $SRL_YAM/1_sim_env/isaac_run.sh $SRL_YAM <your_train_script.py> --headless
```
In your script, start the `AppLauncher` first, then import `YamPickRLEnvCfg` from `yam_pick_rl_env_cfg`, create
`isaaclab.envs.ManagerBasedRLEnv(cfg=YamPickRLEnvCfg())`, and wrap it for your RL library (e.g. the `isaaclab_rl` wrappers for
rsl_rl / skrl / rl_games; `isaaclab_rl` is installed in the sandbox, the RL libraries themselves are not).
