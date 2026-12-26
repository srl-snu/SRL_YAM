#!/bin/bash
#SBATCH -J act_bchain
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/act_chain_%j.out
# for clusters with short time limits: resume from the last checkpoint and queue the next link of the chain (until 100K steps).
source $SRL_YAM/4_policy_training/act/common.sh
[ -f $ACT_WORK/logs/${NAME}_trained ] && { echo ALREADY_TRAINED; exit 0; }
squeue -u $USER -h -t PD -n act_bchain -o %i | grep -q . || sbatch --dependency=afterany:$SLURM_JOB_ID $A/act_resume.sbatch
watcher & WPID=$!
cd $A
$PY/python -u train_delta.py --config_path=$R/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=100000 --save_freq=5000
S=$(basename $(readlink -f $R/checkpoints/last)); [ "$S" = 100000 ] && touch $ACT_WORK/logs/${NAME}_trained; wait $WPID
