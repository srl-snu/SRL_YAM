"""Domain randomization for YAM booth pick data. Ranges follow SimVLA (Baik & Lee) Table 5 where it applies
to a fixed bimanual booth, plus the booth items asked for (light, table colour, profile colour).
`sample(rng, arm, part)` returns one episode's draw; everything is plain JSON so it can be logged per episode."""
import json, math, os
import numpy as np

TABLE_COLORS = {                       # linear RGB albedo
    "wood": (0.80, 0.38, 0.24), "light_wood": (0.85, 0.60, 0.42), "dark_wood": (0.45, 0.22, 0.12),
    "white": (0.88, 0.88, 0.86), "light_gray": (0.60, 0.60, 0.60), "dark_gray": (0.18, 0.18, 0.19),
}
REGION = json.load(open(__file__.replace("dr.py", "placement_region.json")))

def sample_xy(rng, arm, margin=0.06):
    xs, ys = np.array(REGION["xs"]), np.array(REGION["ys"]); m = np.array(REGION[arm], bool)
    # keep clear of the cage profiles (x 0.13..1.27) and of the arm bases / rail (y < 0.12)
    m &= (xs[:, None] > 0.13 + margin) & (xs[:, None] < 1.27 - margin) & (ys[None, :] > 0.12)
    i, j = np.argwhere(m)[rng.integers(m.sum())]
    return float(xs[i] + rng.uniform(-0.01, 0.01)), float(ys[j] + rng.uniform(-0.01, 0.01))

def sample(rng, arm, part):
    t = rng.choice(list(TABLE_COLORS) + ["random"], p=[0.30, 0.10, 0.10, 0.20, 0.10, 0.05, 0.15])
    table = TABLE_COLORS.get(t) or tuple(rng.uniform(0.05, 0.95, 3))
    black_profile = rng.random() < 0.2
    rest = part["rests"][rng.integers(len(part["rests"]))]
    x, y = sample_xy(rng, arm)
    return {
        "arm": arm,
        # ---------------- visual
        "light": {"disk_intensity": float(6000 * 2 ** rng.uniform(-1.5, 1.5)),          # SimVLA: I = I0 * 2^U(-1.5,1.5)
                  "dome_intensity": float(60 * 2 ** rng.uniform(-1.5, 1.5)),
                  "color_temperature": int(rng.choice([2700, 3200, 4000, 5000, 6500, 8000, 9000])),
                  "color": np.clip(1 + rng.normal(0, 0.08, 3), 0.7, 1.3).round(3).tolist(),  # SimVLA: clip(1+N(0,.08^2))
                  "disk_offset": rng.uniform(-0.15, 0.15, 2).round(3).tolist()},             # ceiling light moved in x,y
        "table": {"kind": str(t), "color": [round(float(c), 3) for c in table], "roughness": float(rng.uniform(0.4, 0.8))},
        "profile": {"kind": "black" if black_profile else "silver",
                    "color": ([0.03, 0.03, 0.035] if black_profile else (np.full(3, 0.95) * rng.uniform(0.85, 1.0)).round(3).tolist()),
                    "metallic": float(rng.uniform(0.4, 0.8)), "roughness": float(rng.uniform(0.2, 0.45))},
        "object_color": rng.uniform(0, 1, 3).round(3).tolist(),                              # SimVLA: U(0,1)
        # camera perturbation (important for sim-to-real): extrinsics + intrinsics for every camera
        "camera": {"agentview_pos_noise": rng.normal(0, 0.03, 3).round(4).tolist(),          # SimVLA: N(0, 0.03^2) m
                   "agentview_rot_noise_deg": rng.uniform(-5, 5, 3).round(2).tolist(),        # SimVLA: U(-5,5) deg
                   "agentview_fov_scale": float(rng.uniform(0.92, 1.08)),                     # focal length +-8 %
                   "agentview_pp_shift_px": rng.uniform(-10, 10, 2).round(1).tolist(),        # principal point
                   "wrist_pos_noise": rng.normal(0, 0.005, 3).round(4).tolist(),              # mount tolerance (5 mm)
                   "wrist_rot_noise_deg": rng.uniform(-4, 4, 3).round(2).tolist(),
                   "wrist_fov_scale": float(rng.uniform(0.95, 1.05)),
                   "wrist_pp_shift_px": rng.uniform(-8, 8, 2).round(1).tolist()},
        # ---------------- object physics / placement
        "object": {"rest": int(rest["rest"]), "xy": [round(x, 4), round(y, 4)],
                   "yaw_deg": int(rng.choice(np.arange(0, 360, 30))),                        # SimVLA: Cat{0,30,..,330}
                   "scale": float(np.clip(rng.normal(1, 0.07), 0.85, min(1.15, 0.085 / rest["width"]))),  # N(1,.07^2), must fit the jaws
                   "mass_kg": float(rng.uniform(0.05, 0.5)),                                 # SimVLA: U(0.1,0.5); light parts kept
                   "static_friction": float(rng.uniform(0.4, 0.8)), "dynamic_friction": float(rng.uniform(0.3, 0.6)),
                   "restitution": float(rng.uniform(0.0, 0.3)),
                   "com_offset": [float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.02, 0.02))]},
        # ---------------- robot
        "robot": {"pad_static_friction": float(rng.uniform(0.7, 1.0)), "pad_dynamic_friction": float(rng.uniform(0.5, 1.0)),  # SimVLA
                  "kp_scale": float(rng.normal(1, 0.1)), "kd_scale": float(rng.normal(1, 0.1)),                              # SimVLA x N(1,.1^2)
                  "init_joint_noise": rng.uniform(-0.1, 0.1, 6).round(3).tolist(),                                          # SimVLA U(-.1,.1)
                  "action_delay": int(rng.choice([0, 1, 2]))},                                                              # from our sysid
    }

# ---------------- sanity mode: DR_NOVIS=1 fixes every visual / camera item (nominal booth), only object pose + physics vary
import os as _os
if _os.environ.get("DR_NOVIS") == "1":
    _sample_full = sample
    def sample(rng, arm, part):
        d = _sample_full(rng, arm, part)
        d["light"] = {"disk_intensity": 6000.0, "dome_intensity": 60.0, "color_temperature": 5000, "color": [1.0, 1.0, 1.0], "disk_offset": [0.0, 0.0]}
        d["table"] = {"kind": "wood", "color": list(TABLE_COLORS["wood"]), "roughness": 0.6}
        d["profile"] = {"kind": "silver", "color": [0.9, 0.9, 0.9], "metallic": 0.6, "roughness": 0.3}
        d["object_color"] = [0.15, 0.35, 0.8]
        d["camera"] = {"agentview_pos_noise": [0.0, 0.0, 0.0], "agentview_rot_noise_deg": [0.0, 0.0, 0.0], "agentview_fov_scale": 1.0,
                       "agentview_pp_shift_px": [0.0, 0.0], "wrist_pos_noise": [0.0, 0.0, 0.0], "wrist_rot_noise_deg": [0.0, 0.0, 0.0],
                       "wrist_fov_scale": 1.0, "wrist_pp_shift_px": [0.0, 0.0]}
        d["object"]["scale"] = 1.0
        return d

# ---------------- DR_NONE=1: nothing randomized except the object pose on the table (x, y, yaw). Visual, camera, physics, robot,
# object resting face / scale are all fixed at nominal values.
if _os.environ.get("DR_NONE") == "1":
    _sample_full2 = _sample_full if "_sample_full" in globals() else sample
    def sample(rng, arm, part):
        d = _sample_full2(rng, arm, part)
        d["light"] = {"disk_intensity": 6000.0, "dome_intensity": 60.0, "color_temperature": 5000, "color": [1.0, 1.0, 1.0], "disk_offset": [0.0, 0.0]}
        d["table"] = {"kind": "wood", "color": list(TABLE_COLORS["wood"]), "roughness": 0.6}
        d["profile"] = {"kind": "silver", "color": [0.9, 0.9, 0.9], "metallic": 0.6, "roughness": 0.3}
        d["object_color"] = [0.15, 0.35, 0.8]
        d["camera"] = {"agentview_pos_noise": [0.0, 0.0, 0.0], "agentview_rot_noise_deg": [0.0, 0.0, 0.0], "agentview_fov_scale": 1.0,
                       "agentview_pp_shift_px": [0.0, 0.0], "wrist_pos_noise": [0.0, 0.0, 0.0], "wrist_rot_noise_deg": [0.0, 0.0, 0.0],
                       "wrist_fov_scale": 1.0, "wrist_pp_shift_px": [0.0, 0.0]}
        o = d["object"]
        o.update({"rest": int(part["rests"][0]["rest"]), "scale": 1.0, "mass_kg": 0.2, "static_friction": 0.6,
                  "dynamic_friction": 0.45, "restitution": 0.0, "com_offset": [0.0, 0.0, 0.0]})
        d["robot"] = {"pad_static_friction": 0.85, "pad_dynamic_friction": 0.75, "kp_scale": 1.0, "kd_scale": 1.0,
                      "init_joint_noise": [0.0] * 6, "action_delay": 0}
        return d

# ---------------- DR_BOOTH=1: YAM_SNU_current booth (booth.py), FurnitureBench chair leg. Everything of the default
# randomization is kept, centred on the measured booth (light, table wood, camera pose/intrinsics, white balance), most
# ranges widened; object colour stays near black; object lying on its side, mass 20-100 g.
if os.environ.get("DR_BOOTH"):
    import booth as _B
    _REGION_B = json.load(open(__file__.replace("dr.py", "placement_region_booth.json")))
    BOOTH_TABLE = {"booth_wood": (0.95, 0.66, 0.52), **TABLE_COLORS}
    def sample_xy(rng, arm, margin=0.06):
        xs, ys = np.array(_REGION_B["xs"]), np.array(_REGION_B["ys"]); m = np.array(_REGION_B[arm], bool)
        m &= (xs[:, None] > _B.CAGE_X[0] + margin) & (xs[:, None] < _B.CAGE_X[1] - margin) & (ys[None, :] > 0.12) & (ys[None, :] < _B.BACK_Y - margin)
        i, j = np.argwhere(m)[rng.integers(m.sum())]
        return float(xs[i] + rng.uniform(-0.01, 0.01)), float(ys[j] + rng.uniform(-0.01, 0.01))
    def sample(rng, arm, part):
        kinds = list(BOOTH_TABLE) + ["random"]
        t = rng.choice(kinds, p=[0.30, 0.15, 0.08, 0.07, 0.15, 0.08, 0.05, 0.12])
        table = BOOTH_TABLE.get(t) or tuple(rng.uniform(0.05, 0.95, 3))
        black_profile = rng.random() < 0.2
        g = float(rng.uniform(0.6, 0.95))
        board = (np.clip(g * (1 + rng.uniform(-0.15, 0.15, 3)), 0, 1) if rng.random() < 0.2 else np.full(3, g)).round(3).tolist()
        blk = rng.uniform(0.02, 0.12)
        rest = part["rests"][rng.integers(len(part["rests"]))]
        x, y = sample_xy(rng, arm)
        sf = float(rng.uniform(0.3, 1.0))
        return {
            "arm": arm,
            "light": {"rect_intensity": float(4000 * 2 ** rng.uniform(-2, 2)), "dome_intensity": float(400 * 2 ** rng.uniform(-2, 2)),
                      "color_temperature": int(rng.choice([2700, 3200, 4000, 5000, 6500, 8000, 9000])),
                      "color": np.clip(1 + rng.normal(0, 0.12, 3), 0.6, 1.4).round(3).tolist(),
                      "offset": rng.uniform(-0.25, 0.25, 2).round(3).tolist(), "tilt_deg": float(30 + rng.uniform(-15, 15))},
            "table": {"kind": str(t), "color": [round(float(c), 3) for c in table], "roughness": float(rng.uniform(0.3, 0.9))},
            "profile": {"kind": "black" if black_profile else "silver",
                        "color": ([0.03, 0.03, 0.035] if black_profile else (np.full(3, 0.95) * rng.uniform(0.85, 1.0)).round(3).tolist()),
                        "metallic": float(rng.uniform(0.4, 0.8)), "roughness": float(rng.uniform(0.2, 0.45))},
            "board": {"color": board, "roughness": float(rng.uniform(0.5, 0.9))},
            "object_color": np.clip(blk + rng.uniform(-0.02, 0.02, 3), 0.005, 1).round(4).tolist(),
            "object_roughness": float(rng.uniform(0.3, 0.8)),
            "camera": {"agentview_pos_noise": rng.normal(0, 0.04, 3).round(4).tolist(),
                       "agentview_rot_noise_deg": rng.uniform(-7, 7, 3).round(2).tolist(),
                       "agentview_fov_scale": float(rng.uniform(0.90, 1.10)),
                       "agentview_pp_shift_px": rng.uniform(-15, 15, 2).round(1).tolist(),
                       "wrist_pos_noise": rng.normal(0, 0.008, 3).round(4).tolist(),
                       "wrist_rot_noise_deg": rng.uniform(-6, 6, 3).round(2).tolist(),
                       "wrist_fov_scale": float(rng.uniform(0.93, 1.07)),
                       "wrist_pp_shift_px": rng.uniform(-12, 12, 2).round(1).tolist(),
                       "post": {"wb_gain": (_B.WB_CENTER * np.exp(rng.normal(0, 0.10, 3))).round(4).tolist(),
                                "cam_gain": {k: np.exp(rng.normal(0, 0.03, 3)).round(4).tolist() for k in ("agentview", "wrist_left", "wrist_right")},
                                "ev": float(rng.uniform(-0.3, 0.3)), "noise_sigma": float(rng.uniform(0, 2))}},
            "object": {"rest": int(rest["rest"]), "xy": [round(x, 4), round(y, 4)],
                       "yaw_deg": float(rng.uniform(0, 360)),
                       "scale": float(np.clip(rng.normal(1, 0.07), 0.85, min(1.15, 0.085 / rest["width"]))),
                       "mass_kg": float(rng.uniform(0.02, 0.10)),
                       "static_friction": sf, "dynamic_friction": float(min(sf, rng.uniform(0.2, 0.8))),
                       "restitution": float(rng.uniform(0.0, 0.3)),
                       "com_offset": [float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.02, 0.02))]},
            "robot": {"pad_static_friction": float(rng.uniform(0.6, 1.0)), "pad_dynamic_friction": float(rng.uniform(0.5, 1.0)),
                      "kp_scale": float(rng.normal(1, 0.15)), "kd_scale": float(rng.normal(1, 0.15)),
                      "init_joint_noise": rng.uniform(-0.15, 0.15, 6).round(3).tolist(),
                      "action_delay": int(rng.choice([0, 1, 2, 3]))},
        }

# ---------------- DR_BOOTH_NOMINAL=1 (with DR_BOOTH=1): evaluation with every randomization off. Only the scene itself
# (object resting face, xy, yaw, arm) comes from the draw; visuals, cameras (extrinsics, intrinsics, colour post), physics,
# robot gains, initial joint noise and action delay are all fixed at the nominal measured booth.
if os.environ.get("DR_BOOTH") and os.environ.get("DR_BOOTH_NOMINAL") == "1":
    _sample_booth = sample
    def sample(rng, arm, part):
        d = _sample_booth(rng, arm, part)
        d["light"] = {"rect_intensity": 4000.0, "dome_intensity": 400.0, "color_temperature": 5000, "color": [1.0, 1.0, 1.0],
                      "offset": [0.0, 0.0], "tilt_deg": 30.0}
        d["table"] = {"kind": "booth_wood", "color": list(BOOTH_TABLE["booth_wood"]), "roughness": 0.6}
        d["profile"] = {"kind": "silver", "color": [0.95, 0.95, 0.95], "metallic": 0.6, "roughness": 0.3}
        d["board"] = {"color": [0.8, 0.8, 0.8], "roughness": 0.7}
        d["object_color"] = [0.07, 0.07, 0.07]; d["object_roughness"] = 0.55
        d["camera"] = {"agentview_pos_noise": [0.0, 0.0, 0.0], "agentview_rot_noise_deg": [0.0, 0.0, 0.0], "agentview_fov_scale": 1.0,
                       "agentview_pp_shift_px": [0.0, 0.0], "wrist_pos_noise": [0.0, 0.0, 0.0], "wrist_rot_noise_deg": [0.0, 0.0, 0.0],
                       "wrist_fov_scale": 1.0, "wrist_pp_shift_px": [0.0, 0.0],
                       "post": {"wb_gain": _B.WB_CENTER.round(4).tolist(),
                                "cam_gain": {k: [1.0, 1.0, 1.0] for k in ("agentview", "wrist_left", "wrist_right")},
                                "ev": 0.0, "noise_sigma": 0.0}}
        d["object"].update({"scale": 1.0, "mass_kg": 0.06, "static_friction": 0.65, "dynamic_friction": 0.5,
                            "restitution": 0.0, "com_offset": [0.0, 0.0, 0.0]})
        d["robot"] = {"pad_static_friction": 0.8, "pad_dynamic_friction": 0.75, "kp_scale": 1.0, "kd_scale": 1.0,
                      "init_joint_noise": [0.0] * 6, "action_delay": 0}
        return d
