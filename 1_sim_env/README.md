# Step 1: simulation environment

Isaac Sim 4.5 (`nvcr.io/nvidia/isaac-sim:4.5.0`) + Isaac Lab 2.x (`isaaclab` 0.39) as a singularity sandbox.

## Run
```bash
cp -r 1_sim_env/isaaclab_simvla /path/to/IsaacLab/source/isaaclab/isaaclab/simvla
ISAACLAB_SRC=/path/to/IsaacLab bash 1_sim_env/build_sandbox.sh   # once -> IMPORTS_OK, SANDBOX_TAR_DONE
bash 1_sim_env/setup_node.sh                                      # per node -> SETUP_OK
bash 1_sim_env/isaac_run.sh <workdir> <script.py> [args]          # EXTRA_ENV="K1=V1,K2=V2"
```
- Repo, `$WORK`, Isaac Lab, cuRobo and `$GEN_DEPS` must be inside `SING_BINDS`.

## Files
| File | Purpose |
|---|---|
| `build_sandbox.sh` | build sandbox + deps, write `$ISAAC_SANDBOX_TAR` |
| `setup_node.sh` | unpack tar to `$ISAAC_LOCAL` |
| `isaac_run.sh` | run a script with the sandbox python |
| `pip_override.txt`, `gen_deps_requirements.txt` | pins; data-gen deps (to `$GEN_DEPS`) |
| `isaaclab_simvla/` | `isaaclab.simvla` package |
| `rl_skeleton/yam_pick_rl_env_cfg.py` | untested RL env skeleton ([guide](../docs/guide_rl.md)) |

## Scene in code
- Robot cfg (`YAM_BIMANUAL_CFG`): `3_data_generation/yam_real2sim.py`.
- Booth, mount y, top camera, white balance: `3_data_generation/booth.py`.
- Physics 120 Hz, control 30 Hz.
- Assets: [`assets/README.md`](../assets/README.md).
