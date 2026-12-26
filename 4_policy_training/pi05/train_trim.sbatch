#!/bin/bash
#SBATCH -J pi05_trim
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/trim_%j.out
# pi0.5 training without the first idle segment (batch 256, 10k steps). Original: one B200 (--gres=gpu:B200:1). Resubmitting resumes from the last checkpoint.
# usage: export SRL_YAM=...; cd $SRL_YAM/4_policy_training/pi05; mkdir -p logs; sbatch train_trim.sbatch
R=$SRL_YAM/4_policy_training/pi05
export CFGNAME=pi05_yam_booth_trim OPENPI_KEEP_IDX=$R/assets/keep_trim.npy MEMFRAC=0.85
echo "START $(date) $(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
bash $R/train_pi05.sh booth032_b256_trim --resume; echo "TRAIN_EXIT rc=$? $(date)"
