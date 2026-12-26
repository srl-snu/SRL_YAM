#!/bin/bash
#SBATCH -J act_booth032
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH -o logs/act_%j.out
# DELTA ACT (lerobot) on the booth chair-leg set (DR_BOOTH, y=0.32, 500 L + 500 R): 100K steps, batch 16, chunk 50;
# every 10K checkpoint is evaluated in the booth with the same randomization (16 training scenes + 32 new placements, chunk50).
# usage: export SRL_YAM=...; cd $SRL_YAM/4_policy_training/act; mkdir -p logs; sbatch act_train.sbatch
source $SRL_YAM/4_policy_training/act/common.sh
if [ ! -f $DS/meta/info.json ]; then
  cd $P && $PY/python -u make_lerobot.py --ep_root $WORK/pickgen/episodes_booth032 --per_arm 500 --root $DS --repo_id local/yam_sim_pick_$NAME --ref_info ref_info.json > $ACT_WORK/logs/lerobot_$NAME.log 2>&1 || { echo BUILD_FAIL; exit 1; }
fi
$PY/python -I $A/delta_stats.py $DS $ACT_DELTA > $ACT_WORK/logs/delta_stats_$NAME.log 2>&1 || { echo DELTA_STATS_FAIL; exit 1; }
rm -f $ACT_WORK/logs/${NAME}_trained; watcher & WPID=$!
cd $A; rm -rf $R
$PY/python -u train_delta.py --dataset.repo_id=local/yam_sim_pick_$NAME --dataset.root=$DS --dataset.video_backend=pyav \
  --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=$R --job_name=act_${NAME}_delta --batch_size=16 --steps=100000 --save_freq=10000 --log_freq=100 --num_workers=8 --wandb.enable=false
touch $ACT_WORK/logs/${NAME}_trained; wait $WPID
