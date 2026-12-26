# Assets

| Path | What | Used by |
|---|---|---|
| `isaaclab_assets/YAM_SNU_current_booth_slot.usda` | **current booth** (grooved/slot aluminium profiles, wood table, white boards, ceiling rect light, camera stand). Self-contained. | generation, eval, RL skeleton (default `YAM_STATION_USD`) |
| `isaaclab_assets/YAM_SNU_current_booth.usda` (+ `YAM_SNU_current.usd`) | same booth with plain profiles | system ID (`2_system_id/env.sh`) |
| `isaaclab_assets/YAM_SNU_current_scene.usda` | booth + robot, for viewing in Isaac Sim | manual inspection |
| `isaaclab_assets/data/Robots/YAM/yam_ultra_bimanual_booth/` | bimanual YAM Ultra + linear_4310 grippers + wrist D405, authored in the booth frame (USD is self-contained; URDF + STL meshes to rebuild it; `joint_inertia.json`) | all Isaac steps |
| `isaaclab_assets/data/Robots/YAM/yam_ultra_linear_d405/` | single-arm URDF + meshes | cuRobo (`3_data_generation/yam_ultra_linear_cluster.yml.in`) |
| `objects/usd/fb_chair__leg1.usda` | FurnitureBench chair leg 1 (rigid body, collision from 2 convex pieces) | spawned per env |
| `objects/build/furniturebench/fb_chair__leg1/urdf/` | `slot0.obj` (visual mesh, used for grasp sampling), convex pieces | `gen_loop.py` grasp planner |
| `objects/library.json` | object-library header (parts list empty; the chair leg is in `3_data_generation/library_extra.json`) | `gen_loop.py` |

Booth frame: camera side at +Y looking -Y; arm bases at y=`YAM_MOUNT_Y` (0.32 = real rig: first-joint axis 4 cm inside the
workspace-side profile edge at y=0.28), arms 0.51 m apart, mount (rail) top z=0.74, table top z=0.70. `3_data_generation/booth.py`
spawns the booth and robot into the frame of the pick pipeline (`p_gen = Rz(180) p_booth + T_GEN`).

The booth robot USD has its bases at y=0.34; `booth.py` shifts the robot root by `YAM_MOUNT_Y - 0.34`. Only these chair-leg
assets are included; the larger object library used during development is not.
Meshes of the arm/gripper/cameras derive from i2rt (https://github.com/i2rt-robotics/i2rt); the chair leg from FurnitureBench
(https://github.com/clvrai/furniture-bench, AprilTag texture dropped, coloured black).
