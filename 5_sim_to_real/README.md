# Step 5: sim-to-real

![real rollout](../docs/media/real_rollout_pi05.gif)

Run pi0.5 on the real YAM via [i2rt_SRL](https://github.com/jellyho/i2rt_SRL) (install per its README; not vendored).

## Setup
| Machine | Needs |
|---|---|
| NUC | i2rt_SRL robot server (:11331) + camera server (:11555); 2 YAM arms, D455 `agentview`, 2x D405 wrists |
| Workstation | i2rt_SRL (`I2RT_DIR`) + venv, openpi env from step 4 (`OPENPI_PY`), GPU |

```bash
cp i2rt_config.yaml $I2RT_DIR/config.yaml
huggingface-cli download kyounginbaik/yam-pi05-booth-9999 --local-dir ~/yam_serve/ckpt/yam-pi05-booth-9999   # private; ask for access
```
- Rig calibration `nuc_config.yaml` is lab-specific (`yam-data calibrate`); set `NUC_CONFIG`.
- Checkpoint was trained on older y=0.34 data.

## Run (3 terminals)
```bash
cd $SRL_YAM/5_sim_to_real
bash run_server.sh left              # policy server :8000
bash run_dryrun.sh left --n 20       # read-only; check $YAM_SERVE_DIR/dryrun/*/overlay_*.jpg
bash run_deploy.sh left --rate 15    # half speed
```
- Headless: add `--headless --no-autostart`, start with leader `left.0`.
- Trimmed checkpoint: `$OPENPI_PY serve_real.py <ckpt_dir> --port 8000 --arm left --cfg pi05_yam_booth_trim`.

## Buttons
| Button | Action |
|---|---|
| `left.0` | rollout on/off |
| `left.1` | intervention |
| `right.0` | success + home |
| `right.1` | fail + home |

Rollouts are saved as LeRobot data in `~/lerobot_data_eval`.

## Interface
- Obs: 42-D state, 3 images, prompt.
- Action: (50, 14) absolute joint chunk, 30 Hz, grippers 0=closed 1=open.

## Result
- `kyounginbaik/yam-pi05-booth-9999` (y=0.34 data): first real grasp+lift at half speed.
