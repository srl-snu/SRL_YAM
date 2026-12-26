#!/bin/bash
#SBATCH -J sysid_booth
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:30:00
#SBATCH --array=0-2
#SBATCH -o logs/sysid_%a_%j.out
# Original run: a Slurm cluster with A5000/3090/A6000 GPUs. Set -p (and --qos) for your cluster.
# usage: export SRL_YAM=...; cd $SRL_YAM/2_system_id; mkdir -p logs out; sbatch sysid.sbatch
# same procedure and gain prior as the gains_final.json run (K 3..3000, zeta 0.2..3; 1024 envs, 2048 candidates per task, no command delay), in the new booth
cd $SRL_YAM/2_system_id; source env.sh
T=(aux_insertion_newproc:1117 drawer_opened:1987 pickandplace_distractor_leftcuprightblock:499); t=${T[$SLURM_ARRAY_TASK_ID]}; name=${t%%:*}; len=${t##*:}
timeout 8400 $PY -u systemid.py --robot yam --control joint --data_file $D/$name/trial1/data/chunk-000/file-000.parquet --episode 0 \
  --fps 30 --num_envs 1024 --termination_t $len --max_done 2048 --max_steps $((len*3)) --stiffness_range 3 3000 --zeta_range 0.2 3.0 --json out/sysid_$name.json --headless > logs/sysid_$name.log 2>&1
echo "$name exit=$? $(grep "\[systemid\]" logs/sysid_$name.log | tail -1)"
