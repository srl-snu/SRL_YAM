# Step 3: data generation

> If you find this pipeline useful, please cite [SimVLA](https://arxiv.org/abs/2610.11248): see [Citation](../README.md#citation).

![sim demos](../docs/media/sim_demos_booth032.gif)

- Pipeline (cuRobo planning + domain randomization incl. camera extrinsic/intrinsic perturbation) follows [SimVLA](https://arxiv.org/abs/2610.11248).
- Only y=0.32 `booth032` data is valid (older data had the base misaligned with the profile).
- Ready-made dataset (public, LeRobot v3.0): [kyounginbaik/yam-sim-pick-booth032](https://huggingface.co/datasets/kyounginbaik/yam-sim-pick-booth032)
  ```bash
  hf download kyounginbaik/yam-sim-pick-booth032 --repo-type dataset --local-dir yam_sim_pick_booth032_1000
  ```

## Data
- Chair leg on its side, 20-100 g, random pose.
- 1,344 scenes -> 1,280 successes -> 1,000 episodes (500 L / 500 R), 30 Hz.
- Success = lift > 5 cm.

## Setup
```bash
git clone https://github.com/NVlabs/curobo /path/to/curobo
singularity exec --writable --nv -B <SING_BINDS dirs> $ISAAC_LOCAL/isaac bash -c \
  'cd /path/to/curobo && TORCH_CUDA_ARCH_LIST="8.6;8.9" /isaac-sim/python.sh -m pip install -e . --no-build-isolation'
```
- Set `CUROBO_SRC`, `GEN_DEPS`, `CU12RT_LIB` in `paths.env`.

## Run
```bash
source $SRL_YAM/paths.env && cd $SRL_YAM
bash 3_data_generation/render_curobo_yml.sh            # cuRobo yml (auto if missing)
SMOKE=1 bash 3_data_generation/cluster/gen032_step.sh   # 8-episode smoke test
K=0 bash 3_data_generation/cluster/gen032_step.sh       # one chunk, K = 0..11
cd 3_data_generation/cluster && mkdir -p logs && sbatch gen032.sbatch   # all 12 chunks
```
- Re-run a chunk: delete `$WORK/pickgen/claims/k<K>`.
- `YAM_MOUNT_Y=0.32` is the default; `DR_BOOTH_NOMINAL=1` disables randomization.

## Randomization (`dr.py`, `DR_BOOTH=1`)
| Group | Items |
|---|---|
| cameras | pose + focal + principal point (all 3), white balance, exposure, noise |
| lighting | intensity, colour temperature, position |
| materials | table, profiles, boards, roughness |
| object | mass, friction, scale, pose |
| robot | PD gains x N(1, 0.15), joint noise, command delay 0-3 frames |

## Output: `$WORK/pickgen/episodes_booth032/ep<id>/`
- `agentview.mp4`, `wrist_left.mp4`, `wrist_right.mp4` (640x480)
- `lowdim.npz`: `observation.state` (42-D), `action` (14-D joint targets, grippers 0=closed 1=open)
- `episode.json`: success, randomization, grasp plan
- Convert with `make_lerobot.py` (step 4).
