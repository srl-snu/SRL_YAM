#!/bin/bash
# ACT closed-loop sim evaluation (Isaac Sim sandbox; lerobot must be importable by the sandbox python).
#   usage: bash ev_act.sh STEP MANIFEST START OUT [extra args...]   (checkpoint: $ACT_WORK/run_booth032/checkpoints/STEP)
#   DR=1: same randomization as training; default: nominal measured booth (DR_BOOTH_NOMINAL=1).
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/paths.env" || exit 1
S=$1; MF=$2; ST=$3; O=$4; shift 4; G=$SRL_YAM/3_data_generation; mkdir -p $WORK/eval
NOM=$([ "${DR:-0}" = 1 ] && echo "" || echo ",DR_BOOTH_NOMINAL=1,YAM_ACTION_DELAY=0")
EXTRA_ENV=YAM_SNU_ROOT=$YAM_ASSETS,YAM_BOOTH=1,DR_BOOTH=1,YAM_MOUNT_Y=$YAM_MOUNT_Y,YAM_STATION_USD=$YAM_STATION_USD,YAM_TOPCAM_JSON=$G/topcam_booth.json,ACT_DELTA=$ACT_WORK/delta_stats_booth032_1000.json,PYTHONPATH=$G:$SRL_YAM/2_system_id:$SRL_YAM/4_policy_training/act$NOM \
  bash $SRL_YAM/1_sim_env/isaac_run.sh $G eval_act.py --manifest manifests/manifest_$MF.json --start $ST --gains gains_booth.json --ckpt $ACT_WORK/run_booth032/checkpoints/$S/pretrained_model --n_action_steps 50 --out $WORK/eval/$O "$@"
