# Step 4 — policy training and sim evaluation

Two recipes on the same LeRobot dataset `yam_sim_pick_booth032_1000` (1,000 sim demos, y=0.32 booth):
**pi0.5** with openpi (used on the real robot) and **ACT** with LeRobot (baseline). Both are evaluated closed-loop in the booth.

## 4.1 Dataset (shared)
```bash
export SRL_YAM=/path/to/SRL_YAM; cd $SRL_YAM/4_policy_training/pi05; mkdir -p logs
sbatch build032.sbatch     # CPU only
```
1. `3_data_generation/make_lerobot.py --ep_root $WORK/pickgen/episodes_booth032 --per_arm 500` -> `$LEROBOT_ROOT/yam_sim_pick_booth032_1000`
   (first 500 successes per arm, interleaved; same features as the real hitl data; prompts "pick up the leg with the left/right arm";
   `meta/dr_draws.jsonl` keeps every episode's randomization).
2. `extract.py` -> `$PI05_WORK/frame_cache032` (320x240 JPEG frame cache; `OPENPI_FRAME_CACHE` makes the data loader skip video decoding).
3. `make_trim.py` -> `assets/keep_trim.npy` + `assets/yam_booth1000_trim/norm_stats.json` (included, computed from booth032).

**First-frame idle trimming.** Every generated episode starts with 15 frames in which nothing moves. Trained on them, a chunked policy
learns that "do nothing" is a likely first chunk and can stall at the start. `make_trim.py` drops, per episode, the frames before the last
idle frame; the dataset is untouched — openpi samples only the kept indices (`OPENPI_KEEP_IDX`, patch 02) while action chunks still
read the following frames. Norm stats are recomputed on the kept frames.

## 4.2 pi0.5 (openpi)
Software: openpi at upstream commit `3e0325a` + `pi05/openpi_patches/`:
```bash
git clone https://github.com/Physical-Intelligence/openpi $OPENPI_DIR && cd $OPENPI_DIR && git checkout 3e0325a5e6032a9ab6beef7395fe47ca724980a5
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/01_simvla_fork_vs_upstream_3e0325a.patch   # SimVLA fork: Pi0Config options, frame cache, simvla_policy, ...
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/02_yam_keep_idx.patch                       # OPENPI_KEEP_IDX subset
GIT_LFS_SKIP_SMUDGE=1 uv sync    # then download pi05_base to ~/.cache/openpi/openpi-assets/checkpoints/pi05_base (openpi README)
```
`yam_config.py` registers `pi05_yam_booth` and `pi05_yam_booth_trim`: state 14 (q6 + gripper per arm, from the 42-D state),
3 cameras (agentview -> base, wrist_left, wrist_right), action horizon 50, arm joints as deltas to the current state, grippers
absolute (flipped 1-g to the openpi convention), batch 256, 10k steps, cosine LR 5e-5 (warmup 1k) -> 5e-6, AdamW clip 1.0, EMA 0.999.
```bash
sbatch train_trim.sbatch                                  # recommended (CFGNAME=pi05_yam_booth_trim, OPENPI_KEEP_IDX); one 180 GB-class GPU (B200)
bash train_pi05.sh my_exp --overwrite                     # plain config pi05_yam_booth (run norm.py first to compute its norm stats)
python export/to_bf16.py $PI05_CKPT_DIR/pi05_yam_booth_trim/<exp>/9999/params <out>/params   # bf16 copy for inference
python export/upload.py <out> <hf_org>/<repo>             # private HF upload (login with huggingface-cli; no tokens in code)
```
Copy `assets/<asset_id>/norm_stats.json` next to `params/` (`<out>/assets/<asset_id>/`) so the server can load it.
Released checkpoint: `kyounginbaik/yam-pi05-booth-9999` (private; config `pi05_yam_booth`, trained on the deprecated booth1000 data).

Servers: `serve.sh CKPT [PORT]` runs `serve_yam.py` (plain openpi websocket); `SERVE_PY=serve_yam_rtc.py` adds real-time chunking
(RTC, Black et al. 2025: the next chunk is inpainted toward the not-yet-executed part of the previous one; request keys `rtc_prev`,
`rtc_d`, `rtc_s`; `RTC_BETA`).

## 4.3 ACT (LeRobot)
`act/train_delta.py` = `lerobot-train` with `delta_patch.py`: the 12 arm joints of the 50-step chunk are trained as
`a[t+k] - q[t]` (normalized with `delta_stats.py` over the dataset), grippers absolute; at inference the delta is added back.
Settings: chunk 50, n_action_steps 50, batch 16, 100k steps, save every 10k; each checkpoint is evaluated while training runs.
```bash
cd $SRL_YAM/4_policy_training/act; mkdir -p logs
sbatch act_train.sbatch        # builds delta stats, trains, evaluates 10k..100k (needs ISAACLAB_PY = conda Isaac Lab + lerobot 0.4.2)
sbatch act_resume.sbatch       # alternative for short time limits: resume chain
sbatch act_eval.sbatch 100000  # evaluation only
```

## 4.4 Sim evaluation (`sim_eval/`)
`eval_pi05.py` / `eval_act.py` rebuild the booth exactly as in generation (same manifests/seeds), run the policy closed-loop at 30 Hz
for up to 330 frames and report success (lift > 5 cm), with videos of the first `--video_envs` envs.
```bash
bash pi05/serve.sh <ckpt_dir> 8765 &                                              # YAM_CFG=pi05_yam_booth_trim for trim checkpoints
bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_eval32 0 pi05_eval32_s0 --num_envs 16 --video_envs 16
DR=1 bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_replay16 0 pi05_replay16_dr --num_envs 16   # with training randomization
bash sim_eval/ev_act.sh 100000 booth_eval32 0 act_eval32_s0 --num_envs 16 --video_envs 16
```
`eval_pi05.py` options: `--exec_mode naive|blend|rtc`, `--n_action_steps`, `--sim_delay` (frames of inference delay), `--blend_n`.
Manifests: `booth_eval32` = 32 new placements, `booth_replay16` = first 16 training scenes. Outputs go to `$WORK/eval/<name>/`.
