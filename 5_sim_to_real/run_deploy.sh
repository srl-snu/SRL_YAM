#!/bin/bash
# robot-side deploy (workstation): bash run_deploy.sh [left|right] [extra args...]
#   with GUI:  bash run_deploy.sh left --rate 15            (at the workstation screen or over ssh -X)
#   headless:  bash run_deploy.sh left --rate 15 --headless --no-autostart
#              (no autostart: start with the leader's upper-left button left.0)
ARM=${1:-left}; shift || true
I2RT_DIR=${I2RT_DIR:-$HOME/i2rt_SRL}
export LEROBOT_ENV=${LEROBOT_ENV:-$HOME/yam_ws_venv}
# with uv python, PyQt5 cannot find its platform plugins and crashes -> point to them explicitly.
export QT_QPA_PLATFORM_PLUGIN_PATH=$LEROBOT_ENV/lib/python3.11/site-packages/PyQt5/Qt5/plugins/platforms
if [ -z "$DISPLAY" ] && [[ " $* " != *" --headless "* ]]; then
  echo "No DISPLAY. Run from a terminal on the workstation screen or connect with ssh -X."
  echo "Headless: bash run_deploy.sh $ARM --rate 15 --headless --no-autostart"
  exit 1
fi
cd $I2RT_DIR && exec workstation/yam-data deploy --policy-host 127.0.0.1 --policy-port 8000 --rate 30 \
  --task "pick up the leg with the $ARM arm" --prompt "pick up the leg with the $ARM arm" --root ~/lerobot_data_eval "$@"
