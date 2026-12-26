#!/bin/bash
# usage: train_pi05.sh EXP_NAME [extra openpi args...]     (recommended: CFGNAME=pi05_yam_booth_trim, first idle segment removed)
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/paths.env" || exit 1
R=$SRL_YAM/4_policy_training/pi05; E=$1; shift
export PYTHONPATH=$R:$OPENPI_DIR/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 OPENPI_FRAME_CACHE=$PI05_WORK/frame_cache032 NCCL_NVLS_ENABLE=0 WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.55}; unset JAX_PLATFORMS
export YAM_DATA=${YAM_DATA:-$LEROBOT_ROOT/yam_sim_pick_booth032_1000}
# the trim run starts only after build032.sbatch finished (assets/DATA032_READY); a Slurm job that gets a GPU earlier requeues itself for 1 h later.
if [ "${CFGNAME:-}" = "pi05_yam_booth_trim" ] && [ ! -f $R/assets/DATA032_READY ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  echo "DATA_NOT_READY $(date) -> requeue"; scontrol requeue $SLURM_JOB_ID; sleep 5; scontrol update JobId=$SLURM_JOB_ID StartTime=now+1hour; exit 0
fi
cd $R && exec nice -n 5 $OPENPI_PY -u run_train.py ${CFGNAME:-pi05_yam_booth} --exp-name=$E "$@"
