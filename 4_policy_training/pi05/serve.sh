#!/bin/bash
# policy server for sim evaluation: bash serve.sh CKPT_DIR [PORT]     (SERVE_PY=serve_yam_rtc.py for RTC; YAM_CFG=pi05_yam_booth_trim for the trim config)
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/paths.env" || exit 1
R=$SRL_YAM/4_policy_training/pi05
export PYTHONPATH=$R:$OPENPI_DIR/src PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.3}; unset JAX_PLATFORMS
cd $R && exec $OPENPI_PY -u ${SERVE_PY:-serve_yam.py} $1 ${2:-8765}
