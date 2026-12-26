#!/bin/bash
# run a python script inside the Isaac Sim 4.5 sandbox (shared launcher for all steps).
#   usage: EXTRA_ENV="K1=V1,K2=V2" bash 1_sim_env/isaac_run.sh <workdir> <script.py> [args...]
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env" || exit 1
WD=$1; shift
B=(); for b in ${SING_BINDS//,/ }; do B+=(-B $b); done
exec singularity exec --cleanenv --nv --writable "${B[@]}" -B /etc/vulkan/icd.d/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json \
  --env OMNI_KIT_ACCEPT_EULA=YES,ACCEPT_EULA=Y,PYTHONUNBUFFERED=1,HF_USER=local,HOME=$ISAAC_LOCAL/home${EXTRA_ENV:+,$EXTRA_ENV} \
  $ISAAC_LOCAL/isaac bash -c "mkdir -p $ISAAC_LOCAL/home; cd $WD && /isaac-sim/python.sh -u $*"
