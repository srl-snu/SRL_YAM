#!/bin/bash
# check policy outputs without commanding the robot: bash run_dryrun.sh left [--n 20] [--period 1.0]
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
I2RT_DIR=${I2RT_DIR:-$HOME/i2rt_SRL}; WS_PY=${WS_PY:-$HOME/yam_ws_venv/bin/python}
cd $I2RT_DIR && exec $WS_PY -u $H/dryrun.py "$@"
