#!/bin/bash
#SBATCH -J pk032
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --array=0-11
#SBATCH -o logs/gen032_%a_%j.out
# Slurm example (add -p / --gres=gpu:L40S:1 etc. for your cluster). Original run: one L40S per task, 12 array tasks.
# usage: export SRL_YAM=/path/to/SRL_YAM; cd $SRL_YAM/3_data_generation/cluster; mkdir -p logs; sbatch gen032.sbatch
# Array task k runs rows [112k, 112k+112) of manifest_booth1344.json. Task 0 first runs the 8-episode smoke set.
k=${SLURM_ARRAY_TASK_ID:-0}
[ "$k" = 0 ] && SMOKE=1 bash $SRL_YAM/3_data_generation/cluster/gen032_step.sh
K=$k bash $SRL_YAM/3_data_generation/cluster/gen032_step.sh
