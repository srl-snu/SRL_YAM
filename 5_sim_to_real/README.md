# Step 5: sim-to-real (real robot)

Runs the pi0.5 policy on the real bimanual YAM through the lab's [**i2rt_SRL**](https://github.com/jellyho/i2rt_SRL) repository
(`workstation/yam-data deploy`, policy bridge, NUC robot and camera servers). Nothing from i2rt_SRL is vendored here; install it
by following its own README.

## Setup
- **NUC** (runs [i2rt_SRL](https://github.com/jellyho/i2rt_SRL)): both YAM arms (CAN) + three RealSense cameras (D455 `agentview`,
  D405 `wrist_left` / `wrist_right`); runs the i2rt_SRL robot server (:11331) and camera server (:11555).
- **Rig calibration** `nuc_config.yaml` (camera serials, intrinsics, agentview-to-arm-base extrinsics) is lab-specific and **not** in
  this repo; get it from the rig (`yam-data calibrate`). `dryrun.py` reads it for the overlay from `$NUC_CONFIG`
  (default `$YAM_SERVE_DIR/nuc_config.yaml`, `YAM_SERVE_DIR` default `~/yam_serve`).
- **Workstation** (GPU):
  - i2rt_SRL checkout (`I2RT_DIR`, default `~/i2rt_SRL`) with its python env (default `~/yam_ws_venv`; `LEROBOT_ENV` for
    `run_deploy.sh`, `WS_PY` = its python for `run_dryrun.sh`).
  - Copy `i2rt_config.yaml` to `$I2RT_DIR/config.yaml`. The camera serials are blank on purpose (= accept whatever the NUC streams
    per role); the addresses are the example point-to-point link (NUC 192.168.77.2, workstation 192.168.77.1).
  - An openpi env with the patches of step 4 (`OPENPI_PY`, default `~/openpi/.venv/bin/python`).
  - Checkpoint (private HF repo, access needed; trained on the older y=0.34 data, see the top-level README):
    `huggingface-cli download kyounginbaik/yam-pi05-booth-9999 --local-dir ~/yam_serve/ckpt/yam-pi05-booth-9999`

## Run (three terminals on the workstation)
```bash
cd $SRL_YAM/5_sim_to_real            # in each terminal
bash run_server.sh left              # 1. policy server on :8000 (CKPT=<dir> to override; the arm selects the training prompt)
bash run_dryrun.sh left --n 20       # 2. read-only check: robot commands are blocked; writes plots, frames and overlay_*.jpg
                                     #    (first action chunk drawn on the top camera) to $YAM_SERVE_DIR/dryrun/<time>_<arm>/
bash run_deploy.sh left --rate 15    # 3. deploy at half speed (policy chunks executed at 15 Hz instead of 30)
bash run_deploy.sh left --rate 15 --headless --no-autostart   # without a display: start with the leader's left.0 button
```
`run_server.sh` serves config `pi05_yam_booth` (the released checkpoint). For a checkpoint trained with `pi05_yam_booth_trim`, start
the server directly: `$OPENPI_PY serve_real.py <ckpt_dir> --port 8000 --arm left --cfg pi05_yam_booth_trim`.
`run_dryrun.sh` also accepts `--period` (s between queries), `--no-camera` and `--fake-images` (connection test).

Deploy buttons (from `i2rt_config.yaml`): `left.0` rollout on/off, `left.1` intervention, `right.0` success + home, `right.1` fail + home.
Rollouts are recorded as a LeRobot dataset under `~/lerobot_data_eval`.

## Protocol
`serve_real.py` speaks the openpi websocket protocol of the i2rt_SRL policy bridge. Observation: `observation/state` (42 = per arm
[position 7, velocity 7, effort 7], left then right), three images (`observation/images/agentview`, `wrist_left`, `wrist_right`; 240x320
announced in the handshake), prompt. It returns a (50, 14) absolute action chunk `[L j1-6, L g, R j1-6, R g]` (gripper 1 = open).
Prompts other than the two training prompts are replaced by the training prompt for `--arm`.

## Result
First real rollout with the released checkpoint (trained on y=0.34 `booth1000` data), at `--rate 15`: the arm reached the chair leg,
grasped it and lifted it. The `booth032` + trimming policy has not been run on the robot yet.

## Files
`serve_real.py`, `run_server.sh`, `run_dryrun.sh`, `dryrun.py`, `run_deploy.sh`, `i2rt_config.yaml` (workstation config),
`yam_config.py` (symlink to `4_policy_training/pi05/yam_config.py`; registers the pi0.5 configs).
