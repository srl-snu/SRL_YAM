# Assets

| Path | What | Used by |
|---|---|---|
| `isaaclab_assets/YAM_SNU_current_booth_slot.usda` | current booth (slot profiles) | gen, eval, RL (default) |
| `isaaclab_assets/YAM_SNU_current_booth.usda` | booth, plain profiles | system ID |
| `isaaclab_assets/YAM_SNU_current_scene.usda` | booth + robot | viewing |
| `isaaclab_assets/data/Robots/YAM/yam_ultra_bimanual_booth/` | bimanual YAM (USD, URDF, meshes) | all sim steps |
| `isaaclab_assets/data/Robots/YAM/yam_ultra_linear_d405/` | single-arm URDF | cuRobo |
| `objects/usd/fb_chair__leg1.usda` | FurnitureBench chair leg | object |
| `objects/build/furniturebench/fb_chair__leg1/urdf/` | visual mesh, convex pieces | grasp planner |

## Booth frame
- Arm bases at `YAM_MOUNT_Y=0.32` (robot USD is at 0.34; `booth.py` shifts it).
- Arms 0.51 m apart; mount top z=0.74; table top z=0.70.

Sources: arm meshes from i2rt; chair leg from FurnitureBench.
