#!/bin/bash
# pi0.5 closed-loop sim evaluation (Isaac Sim sandbox). Start the policy server first (4_policy_training/pi05/serve.sh).
#   usage: bash ev_pi.sh HOST:PORT MANIFEST START OUT [extra args...]
#   e.g.:   bash ev_pi.sh 127.0.0.1:8765 booth_eval32 0 pi05_trim_eval32 --num_envs 16 --video_envs 16
#   DR=1: same randomization as training; default: nominal measured booth (DR_BOOTH_NOMINAL=1).
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/paths.env" || exit 1
S=$1; MF=$2; ST=$3; O=$4; shift 4; G=$SRL_YAM/3_data_generation; mkdir -p $WORK/eval
NOM=$([ "${DR:-0}" = 1 ] && echo "" || echo ",DR_BOOTH_NOMINAL=1,YAM_ACTION_DELAY=0")
EXTRA_ENV=YAM_SNU_ROOT=$YAM_ASSETS,YAM_BOOTH=1,DR_BOOTH=1,YAM_MOUNT_Y=$YAM_MOUNT_Y,YAM_STATION_USD=$YAM_STATION_USD,YAM_TOPCAM_JSON=$G/topcam_booth.json,PYTHONPATH=$G:$SRL_YAM/2_system_id$NOM \
  bash $SRL_YAM/1_sim_env/isaac_run.sh $G eval_pi05.py --manifest manifests/manifest_$MF.json --start $ST --gains gains_booth.json --ckpt $S --n_action_steps 50 --out $WORK/eval/$O "$@"
