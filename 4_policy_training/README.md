# Step 4: policy training and sim evaluation

Two recipes on the same LeRobot dataset `yam_sim_pick_booth032_1000` (1,000 sim demos, y=0.32 booth):
**pi0.5** with openpi (the policy used on the real robot) and **ACT** with LeRobot (baseline). Both are evaluated closed-loop in the booth.

Status: the released pi0.5 checkpoint (`kyounginbaik/yam-pi05-booth-9999`, config `pi05_yam_booth`) was trained on the deprecated
y=0.34 `booth1000` data. pi0.5 on `booth032` with idle trimming (`pi05_yam_booth_trim`) has no released checkpoint yet, and ACT has
not been trained on `booth032` yet. The commands below are the recipe to do both.

## 4.1 Dataset (shared)
```bash
cd $SRL_YAM/4_policy_training/pi05 && mkdir -p logs
sbatch build032.sbatch     # CPU only; uses LEROBOT_PY, OPENPI_PY, OPENPI_DIR; writes assets/DATA032_READY when done
```
It runs three steps:
1. `3_data_generation/make_lerobot.py --ep_root $WORK/pickgen/episodes_booth032 --per_arm 500` -> `$LEROBOT_ROOT/yam_sim_pick_booth032_1000`
   (first 500 successes per arm, interleaved; same features as the real teleop data; prompts "pick up the leg with the left/right arm";
   `meta/dr_draws.jsonl` keeps every episode's randomization).
2. `extract.py` -> `$PI05_WORK/frame_cache032` (320x240 JPEG frame cache; with `OPENPI_FRAME_CACHE` the patched data loader skips video decoding).
3. `make_trim.py` -> `assets/keep_trim.npy` + `assets/yam_booth1000_trim/norm_stats.json` (the latter is included, computed from booth032;
   the asset id keeps its old name for compatibility).

**First-idle-frame trimming.** Every generated episode starts with 15 frames in which nothing moves. Trained on them, a chunked policy
learns that "do nothing" is a likely first chunk and can stall at the start. `make_trim.py` drops, per episode, the frames before the
last idle frame. The dataset itself is untouched: openpi samples only the kept indices (`OPENPI_KEEP_IDX`, patch 02), while action
chunks still read the following frames. Norm stats are recomputed on the kept frames.

## 4.2 pi0.5 (openpi)
Software: openpi at upstream commit `3e0325a` + `pi05/openpi_patches/`:
```bash
git clone https://github.com/Physical-Intelligence/openpi $OPENPI_DIR && cd $OPENPI_DIR && git checkout 3e0325a5e6032a9ab6beef7395fe47ca724980a5
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/01_simvla_fork_vs_upstream_3e0325a.patch   # SimVLA fork: Pi0Config options, frame cache, simvla_policy, ...
git apply $SRL_YAM/4_policy_training/pi05/openpi_patches/02_yam_keep_idx.patch                       # OPENPI_KEEP_IDX subset
GIT_LFS_SKIP_SMUDGE=1 uv sync    # then download pi05_base to ~/.cache/openpi/openpi-assets/checkpoints/pi05_base (see the openpi README)
```
`pi05/yam_config.py` registers `pi05_yam_booth` and `pi05_yam_booth_trim`: state 14 (q6 + gripper per arm, taken from the 42-D state),
3 cameras (agentview -> base, wrist_left, wrist_right), action horizon 50, arm joints as deltas to the current state, grippers
absolute (flipped with 1-g to the openpi convention 1 = closed), batch 256, 10k steps, cosine LR 5e-5 (warmup 1k) -> 5e-6,
AdamW clip 1.0, EMA 0.999. `YAM_DATA` overrides the dataset path.
```bash
cd $SRL_YAM/4_policy_training/pi05
sbatch train_trim.sbatch                  # recommended: CFGNAME=pi05_yam_booth_trim + OPENPI_KEEP_IDX; exp booth032_b256_trim; one 180 GB-class GPU (B200)
                                          # waits (requeues) until assets/DATA032_READY exists; resubmitting resumes
# plain config pi05_yam_booth (no trimming): compute its norm stats first, then train
PYTHONPATH=$PWD:$OPENPI_DIR/src $OPENPI_PY norm.py    # -> assets/yam_booth1000/
bash train_pi05.sh my_exp --overwrite
```
Checkpoints: `$PI05_CKPT_DIR/<config>/<exp>/<step>/`. Export for inference and (optionally) upload:
```bash
$OPENPI_PY export/to_bf16.py $PI05_CKPT_DIR/pi05_yam_booth_trim/booth032_b256_trim/9999/params <out>/params
mkdir -p <out>/assets && cp -r assets/yam_booth1000_trim <out>/assets/      # the server loads norm stats from <out>/assets/<asset_id>/
$OPENPI_PY export/upload.py <out> <hf_user_or_org>/<repo>                     # private HF repo; log in with huggingface-cli (no tokens in code)
```

Policy servers for sim evaluation: `pi05/serve.sh CKPT_DIR [PORT]` (default port 8765) runs `serve_yam.py` (plain openpi websocket;
`YAM_CFG` selects the config, default `pi05_yam_booth`). `SERVE_PY=serve_yam_rtc.py` adds real-time chunking (RTC, Black et al. 2025:
the next chunk is inpainted toward the not-yet-executed part of the previous one; request keys `rtc_prev`, `rtc_d`, `rtc_s`; guidance
weight `RTC_BETA`, default 5).

## 4.3 ACT (LeRobot)
`act/train_delta.py` = `lerobot-train` with `delta_patch.py`: the 12 arm joints of the 50-step chunk are trained as
`a[t+k] - q[t]` (normalized with stats from `delta_stats.py`), grippers absolute; at inference the delta is added back.
Settings: chunk 50, n_action_steps 50, batch 16, 100k steps, save every 10k; each checkpoint is evaluated in sim while training runs.
All three jobs use `ISAACLAB_PY` (conda Isaac Lab + lerobot 0.4.2) for both training and evaluation; outputs go to `$ACT_WORK/run_booth032`.
```bash
cd $SRL_YAM/4_policy_training/act && mkdir -p logs
sbatch act_train.sbatch          # builds the dataset if missing, delta stats, trains, evaluates 10k..100k
sbatch act_resume.sbatch         # alternative for short time limits: resumes from the last checkpoint and queues the next link
sbatch act_eval.sbatch 100000    # evaluation only (default steps: 100000 060000 020000)
```

## 4.4 Sim evaluation (`sim_eval/`)
`eval_pi05.py` / `eval_act.py` rebuild the booth exactly as in generation (same manifests and seeds), run the policy closed-loop at
30 Hz for up to 330 frames and report success (lift > 5 cm), with videos of the first `--video_envs` envs. The wrappers run them in
the sandbox; by default in the nominal booth (`DR_BOOTH_NOMINAL=1`, no action delay), with `DR=1` using the training randomization.
```bash
cd $SRL_YAM/4_policy_training
YAM_CFG=pi05_yam_booth_trim bash pi05/serve.sh <ckpt_dir> 8765 &          # YAM_CFG must match the checkpoint's config
bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_eval32 0 pi05_eval32_s0 --num_envs 16 --video_envs 16
DR=1 bash sim_eval/ev_pi.sh 127.0.0.1:8765 booth_replay16 0 pi05_replay16_dr --num_envs 16
bash sim_eval/ev_act.sh 100000 booth_eval32 0 act_eval32_s0 --num_envs 16 --video_envs 16     # checkpoint $ACT_WORK/run_booth032/checkpoints/100000
```
Arguments: `ev_pi.sh HOST:PORT MANIFEST START OUT [args]`, `ev_act.sh STEP MANIFEST START OUT [args]`. Both pass `--n_action_steps 50`.
Extra `eval_pi05.py` options: `--exec_mode naive|blend|rtc`, `--n_action_steps`, `--sim_delay` (frames of inference delay), `--blend_n`,
`--max_frames`. Manifests: `booth_eval32` = 32 new placements, `booth_replay16` = first 16 training scenes. Outputs: `$WORK/eval/<OUT>/`.
