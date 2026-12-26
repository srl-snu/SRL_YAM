#!/bin/bash
# unpack the saved Isaac Sim sandbox onto this node's local disk (skip if already there)
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env" || exit 1
if [ ! -x $ISAAC_LOCAL/isaac/isaac-sim/python.sh ]; then
  mkdir -p $ISAAC_LOCAL/home && tar -C $ISAAC_LOCAL -xf $ISAAC_SANDBOX_TAR
fi
# bind mount points must exist inside a --writable sandbox
for b in ${SING_BINDS//,/ }; do mkdir -p $ISAAC_LOCAL/isaac$b; done; mkdir -p $ISAAC_LOCAL/home
ls $ISAAC_LOCAL/isaac/isaac-sim/python.sh && echo SETUP_OK on $(hostname)
