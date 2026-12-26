#!/bin/bash
# start the policy server (GPU workstation): bash run_server.sh [left|right] [extra serve_real.py args, e.g. --cfg pi05_yam_booth_trim]   (default left)
#   CKPT: folder downloaded from the private HF repo kyounginbaik/yam-pi05-booth-9999 (params/ + assets/)
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); [ -f $H/../paths.env ] && source $H/../paths.env
ARM=${1:-left}; CK=${CKPT:-$HOME/yam_serve/ckpt/yam-pi05-booth-9999}; OPENPI_PY=${OPENPI_PY:-$HOME/openpi/.venv/bin/python}
LOG=${YAM_SERVE_DIR:-$H}/server_$(date +%m%d).log
cd $H && exec $OPENPI_PY -u serve_real.py "$CK" --port 8000 --arm "$ARM" "${@:2}" 2>&1 | tee -a $LOG
