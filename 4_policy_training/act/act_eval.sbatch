#!/bin/bash
#SBATCH -J act_beval
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/act_eval_%j.out
# eval only: sbatch act_eval.sbatch [STEP ...]   (checkpoints in $ACT_WORK/run_booth032/checkpoints/<STEP>)
source $SRL_YAM/4_policy_training/act/common.sh
for s in ${@:-100000 060000 020000}; do evalck $s booth_eval32:0 booth_eval32:16 booth_replay16:0; done
echo ALL_EVAL_FINISHED
