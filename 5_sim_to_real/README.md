# Step 5 — sim-to-real (real robot)

Runs the pi0.5 policy on the real bimanual YAM through the lab's **i2rt_SRL** repository (`workstation/yam-data deploy`, policy
bridge, NUC robot/camera servers). Nothing from i2rt_SRL is vendored here.

## Setup
- **NUC**: both YAM arms (CAN) + three RealSense cameras (D455 `agentview`, D405 `wrist_left` / `wrist_right`); runs the i2rt_SRL robot
  server (:11331) and camera server (:11555). Its calibration file (`nuc_config.yaml`: camera serials, intrinsics, agentview-to-arm-base
  extrinsics) is lab-specific and **not** in this repo; get it from the rig (`yam-data calibrate`). `dryrun.py` reads it for the overlay.
- **Workstation** (GPU): i2rt_SRL checkout (`I2RT_DIR`, default `~/i2rt_SRL`) with its python env (`LEROBOT_ENV`, default `~/yam_ws_venv`),
  and an openpi env with the patches of step 4 (`OPENPI_PY`). Copy `i2rt_config.yaml` to `$I2RT_DIR/config.yaml`; the camera serials
  are blank on purpose (= accept whatever the NUC streams per role); addresses are the example point-to-point link.
- Checkpoint: `huggingface-cli download kyounginbaik/yam-pi05-booth-9999 --local-dir ~/yam_serve/ckpt/yam-pi05-booth-9999` (private; access needed).

## Run (three terminals on the workstation)
```bash
bash run_server.sh left                    # 1. policy server :8000 (CKPT=..., --arm sets the training prompt)
bash run_dryrun.sh left --n 20             # 2. read-only check: robot commands are blocked; writes plots, frames and
                                           #    overlay_*.jpg (first action chunk drawn on the top camera) to $YAM_SERVE_DIR/dryrun/
bash run_deploy.sh left --rate 15          # 3. deploy at half speed (policy chunks executed at 15 Hz instead of 30)
bash run_deploy.sh left --rate 15 --headless --no-autostart   # without a display: start with the leader's left.0 button
```
Deploy buttons (from `i2rt_config.yaml`): `left.0` rollout on/off, `left.1` intervention, `right.0` success + home, `right.1` fail + home.
Rollouts are recorded as a LeRobot dataset under `~/lerobot_data_eval`.

## Protocol
`serve_real.py` speaks the openpi websocket protocol of the i2rt_SRL bridge: observation `observation/state` (42 = pos, vel, effort
x 7 x 2 arms), three images (240x320 announced in the handshake), prompt; returns a (50, 14) absolute action chunk (gripper 1=open).

## Result
First real rollout (`--rate 15`): the arm reached the chair leg, grasped it and lifted it.

## Files
`serve_real.py`, `run_server.sh`, `run_dryrun.sh`, `dryrun.py`, `run_deploy.sh`, `i2rt_config.yaml` (workstation config),
`yam_config.py` (symlink to `4_policy_training/pi05/yam_config.py`; registers the pi0.5 configs).
