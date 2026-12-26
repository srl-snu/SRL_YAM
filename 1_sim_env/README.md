# Step 1 — simulation environment

Goal: the real booth and robot in Isaac Sim, runnable headless on a GPU cluster.

## Software
- **Isaac Sim 4.5** (container `nvcr.io/nvidia/isaac-sim:4.5.0`) used as a writable singularity sandbox.
- **Isaac Lab 2.x** (`isaaclab` 0.39) installed into the sandbox python, plus the add-on package **`isaaclab_simvla/`** from this
  folder (copy it to `<IsaacLab>/source/isaaclab/isaaclab/simvla/`). It provides `isaaclab.simvla` (shared buffers, rotation
  utilities) imported by system ID and by `yam_real2sim.py`. We ran the SimVLA fork of Isaac Lab; upstream Isaac Lab 2.x plus
  this package is expected to work but was not re-tested.
- python deps inside the sandbox: lerobot 0.4.2, trimesh, scipy, imageio, av, openpi-client (see `build_sandbox.sh`).
- cuRobo for step 3 (see `3_data_generation/README.md`).

## Files
| File | Purpose |
|---|---|
| `build_sandbox.sh` | one-time: build the sandbox from the NGC image, install Isaac Lab + deps, write `$ISAAC_SANDBOX_TAR` |
| `setup_node.sh` | per node: unpack the tar to `$ISAAC_LOCAL` (node-local disk) |
| `isaac_run.sh` | run `<script.py>` with `/isaac-sim/python.sh` inside the sandbox (`EXTRA_ENV` adds env vars) |
| `pip_override.txt`, `gen_deps_requirements.txt` | pinned overrides (keep the container's torch) / extra packages for generation |
| `isaaclab_simvla/` | `isaaclab.simvla` package |
| `rl_skeleton/yam_pick_rl_env_cfg.py` | manager-based RL env **skeleton** on the same scene (see `docs/guide_rl.md`) |

## Commands
```bash
cp paths.env.example paths.env && $EDITOR paths.env; export SRL_YAM=$PWD
ISAACLAB_SRC=/path/to/IsaacLab bash 1_sim_env/build_sandbox.sh      # once
bash 1_sim_env/setup_node.sh                                         # on every compute node (prints SETUP_OK)
```
The repository, `WORK` and the editable Isaac Lab checkout must be inside the `SING_BINDS` directories.

## The scene in code
- Robot articulation, actuators, cameras: `3_data_generation/yam_real2sim.py` (`YAM_BIMANUAL_CFG`, D405 intrinsics, `GRIP_STROKE`=0.0475 m).
- Booth placement, mount y, top camera (`topcam_booth.json`: pose + fitted focal length), white balance (`wb_center.json`): `3_data_generation/booth.py`.
- Physics 120 Hz, control 30 Hz (decimation 4), as on the real robot.
- Asset details: `assets/README.md`.
