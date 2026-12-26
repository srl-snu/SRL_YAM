# Step 1: simulation environment

Goal: the real booth and robot in Isaac Sim, runnable headless on a GPU cluster.

## Software
- **Isaac Sim 4.5** (`nvcr.io/nvidia/isaac-sim:4.5.0`), used as a writable singularity sandbox.
- **Isaac Lab 2.x** (`isaaclab` 0.39) installed editable into the sandbox python, plus the add-on package
  [`isaaclab_simvla/`](isaaclab_simvla) from this folder, copied to `<IsaacLab>/source/isaaclab/isaaclab/simvla/`. It provides
  `isaaclab.simvla` (shared buffers, rotation utilities) used by system ID and `yam_real2sim.py`. We ran the SimVLA fork of
  Isaac Lab; upstream Isaac Lab 2.x plus this package is expected to work but was not re-tested.
- Python packages inside the sandbox (lerobot 0.4.2, trimesh, scipy, imageio, av, openpi-client, ...) are installed by `build_sandbox.sh`.
- cuRobo is needed only for step 3 (see [`3_data_generation/README.md`](../3_data_generation/README.md#software)).

## Files
| File | Purpose |
|---|---|
| `build_sandbox.sh` | once: build the sandbox from the NGC image, install Isaac Lab + deps, install `gen_deps_requirements.txt` into `$GEN_DEPS`, write `$ISAAC_SANDBOX_TAR` |
| `setup_node.sh` | per compute node: unpack the tar to `$ISAAC_LOCAL` (node-local disk); prints `SETUP_OK` |
| `isaac_run.sh` | `isaac_run.sh <workdir> <script.py> [args]`: run a script with `/isaac-sim/python.sh` inside the sandbox; `EXTRA_ENV="K1=V1,K2=V2"` adds env vars |
| `pip_override.txt` | pins that keep the container's torch |
| `gen_deps_requirements.txt` | extra packages for data generation (installed to `$GEN_DEPS`) |
| `isaaclab_simvla/` | the `isaaclab.simvla` package |
| `rl_skeleton/yam_pick_rl_env_cfg.py` | manager-based RL env **skeleton** on the same scene (not run yet; see [`docs/guide_rl.md`](../docs/guide_rl.md)) |

## Commands
```bash
cd SRL_YAM && cp paths.env.example paths.env && $EDITOR paths.env && export SRL_YAM=$PWD
cp -r 1_sim_env/isaaclab_simvla /path/to/IsaacLab/source/isaaclab/isaaclab/simvla
ISAACLAB_SRC=/path/to/IsaacLab bash 1_sim_env/build_sandbox.sh      # once (prints IMPORTS_OK, SANDBOX_TAR_DONE)
bash 1_sim_env/setup_node.sh                                         # on every compute node (prints SETUP_OK)
```
The repository, `$WORK`, the Isaac Lab checkout, cuRobo and `$GEN_DEPS` must all be inside the `SING_BINDS` directories
(they are bind-mounted into the container).

## The scene in code
- Robot articulation, actuators, delayed joint-position action, D405 intrinsics, `GRIP_STROKE` = 0.0475 m:
  `3_data_generation/yam_real2sim.py` (`YAM_BIMANUAL_CFG`).
- Booth placement, mount y, top camera (`topcam_booth.json`: pose + fitted focal length), white balance (`wb_center.json`):
  `3_data_generation/booth.py`.
- Physics 120 Hz, control 30 Hz (decimation 4), as on the real robot.
- Asset files and booth frame: [`assets/README.md`](../assets/README.md).
