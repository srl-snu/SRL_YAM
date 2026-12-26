#!/bin/bash
# One-time: build the Isaac Sim 4.5 singularity sandbox, install Isaac Lab + python deps into it, and tar it
# (setup_node.sh unpacks the tar onto each node's local disk). This is the procedure we used; adapt versions if needed.
#   usage: ISAACLAB_SRC=/path/to/IsaacLab bash build_sandbox.sh
#   ISAACLAB_SRC: an Isaac Lab 2.x checkout (isaaclab 0.39). Copy isaaclab_simvla/ into source/isaaclab/isaaclab/simvla first.
set -ex
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env"
H=$SRL_YAM/1_sim_env; mkdir -p $ISAAC_LOCAL/tmp; cd $ISAAC_LOCAL
SINGULARITY_TMPDIR=$ISAAC_LOCAL/tmp singularity build --sandbox isaac docker://nvcr.io/nvidia/isaac-sim:4.5.0
for b in ${SING_BINDS//,/ }; do mkdir -p isaac$b; done
B=(); for b in ${SING_BINDS//,/ }; do B+=(-B $b); done
singularity exec --writable --nv "${B[@]}" isaac bash -c "
  set -ex; PYB=/isaac-sim/kit/python/bin/python3
  \$PYB -m pip install uv; U=\"\$PYB -m uv\"; export UV_LINK_MODE=copy
  \$U pip install --python \$PYB --override $H/pip_override.txt lerobot==0.4.2 trimesh scipy imageio av==15.1.0 draccus==0.10.0 einops safetensors \
     'onnx==1.16.1' 'prettytable==3.3.0' toml gymnasium 'pyglet<2' transformers warp-lang 'pillow==11.0.0' 'starlette==0.46.0' setuptools openpi-client opencv-python-headless
  \$U pip install --python \$PYB --no-build-isolation 'flatdict==4.0.1'
  for p in isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks; do \$U pip install --python \$PYB --no-deps --no-build-isolation -e $ISAACLAB_SRC/source/\$p; done
  /isaac-sim/python.sh -c 'import torch,lerobot,isaaclab,isaaclab.simvla;print(\"IMPORTS_OK\",torch.__version__,torch.cuda.is_available())'"
# extra packages for gen_loop.py (put first on PYTHONPATH via YAM_DEPS_FIRST, e.g. networkx for cuRobo)
singularity exec --writable "${B[@]}" isaac /isaac-sim/kit/python/bin/python3 -m pip install --no-deps --target $GEN_DEPS -r $H/gen_deps_requirements.txt
tar -C $ISAAC_LOCAL -cf $ISAAC_SANDBOX_TAR isaac && echo SANDBOX_TAR_DONE $ISAAC_SANDBOX_TAR
