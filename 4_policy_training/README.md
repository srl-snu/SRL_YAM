# Step 4: policy training and sim evaluation

Dataset `yam_sim_pick_booth032_1000` (1,000 sim demos, y=0.32). pi0.5 (openpi) for the robot; ACT (LeRobot) as baseline.

Status: HF checkpoint `kyounginbaik/yam-pi05-booth-9999` was trained on older y=0.34 data; no booth032/trimmed checkpoint yet; ACT not yet trained on booth032.

## 4.1 Dataset
```bash
cd $SRL_YAM/4_policy_training/pi05 && mkdir -p logs
sbatch build032.sbatch   # make_lerobot.py -> extract.py (frame cache) -> make_trim.py (idle trim + norm stats)
```
- Trim: drops the 15 idle frames at episode start so the policy does not stall; dataset untouched (`OPENPI_KEEP_IDX`).

## 4.2 pi0.5 (openpi)
```bash
git clone https://github.com/Physical-Intelligence/openpi $OPENPI_DIR && cd $OPENPI_DIR && git checkout 3e0325a5e6032a9ab6beef7395fe47ca724980a5
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/01_simvla_fork_vs_upstream_3e0325a.patch
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/02_yam_keep_idx.patch
GIT_LFS_SKIP_SMUDGE=1 uv sync    # then download pi05_base (see openpi README)
cd $SRL_YAM/4_policy_training/pi05
sbatch train_trim.sbatch         # config pi05_yam_booth_trim, 1 B200-class GPU, resumable
```
- Config (`yam_config.py`): 14-D state, 3 cameras, horizon 50, delta arm joints, batch 256, 10k steps.
- Untrimmed: `PYTHONPATH=$PWD:$OPENPI_DIR/src $OPENPI_PY norm.py && bash train_pi05.sh my_exp --overwrite`.
- Export:
```bash
$OPENPI_PY export/to_bf16.py $PI05_CKPT_DIR/pi05_yam_booth_trim/booth032_b256_trim/9999/params <out>/params
mkdir -p <out>/assets && cp -r assets/yam_booth1000_trim <out>/assets/
$OPENPI_PY export/upload.py <out> <hf_user>/<repo>   # optional
```

## 4.3 ACT (LeRobot)
```bash
cd $SRL_YAM/4_policy_training/act && mkdir -p logs
sbatch act_train.sbatch          # dataset, delta stats, train 100k, eval each 10k
sbatch act_resume.sbatch         # for short time limits
sbatch act_eval.sbatch 100000    # eval only
```
- Chunk 50, delta arm joints, batch 16; uses `ISAACLAB_PY`.

## 4.4 Sim evaluation
```bash
cd $SRL_YAM/4_policy_training
YAM_CFG=pi05_yam_booth_trim bash pi05/serve.sh <ckpt_dir> 8765 &
bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_eval32 0 pi05_eval32_s0 --num_envs 16 --video_envs 16
DR=1 bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_replay16 0 pi05_replay16_dr --num_envs 16
bash sim_eval/ev_act.sh 100000 booth_eval32 0 act_eval32_s0 --num_envs 16 --video_envs 16
```
- `booth_eval32` = new placements, `booth_replay16` = training scenes; default nominal booth, `DR=1` randomized.
- `eval_pi05.py --exec_mode naive|blend|rtc` (RTC: `SERVE_PY=serve_yam_rtc.py`); outputs in `$WORK/eval/<OUT>/`.
