"""YAM_SNU_current booth (user-built, arms 0.51 m apart) for gen_loop.py / eval_act.py, enabled by YAM_BOOTH=1.

The booth USD and the booth robot are authored in the booth frame (camera at +Y looking -Y). They are spawned with a
root pose that maps them into the frame the pick pipeline was written in (arms at y=-0.015 facing +Y, booth centre
x=0.68), so only a few constants change:  p_gen = Rz(180) p_booth + T_GEN.
"""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("YAM_SNU_ROOT", os.path.normpath(os.path.join(HERE, "..", "assets", "isaaclab_assets")))
STATION_USD = os.environ.get("YAM_STATION_USD", f"{ROOT}/YAM_SNU_current_booth_slot.usda")   # current booth: grooved (slot) profiles
ROBOT_USD = f"{ROOT}/data/Robots/YAM/yam_ultra_bimanual_booth/yam_ultra_bimanual_booth.usd"
T_GEN = np.array([0.665, 0.325, 0.027])          # booth rail top 0.74 -> 0.767, rail centre y 0.34 -> -0.015, arm midpoint -> x 0.68
Q_GEN = (0.0, 0.0, 0.0, 1.0)                      # wxyz, yaw 180 deg
RZ = np.diag([-1.0, -1.0, 1.0])
def to_gen(p): return RZ @ np.asarray(p, float) + T_GEN

TABLE_Z = 0.70 + T_GEN[2]                         # 0.727
RAIL_TOP = 0.74 + T_GEN[2]                        # 0.767
# YAM_MOUNT_Y: arm base y in the booth frame. The booth robot USD has its bases at 0.34 (rail centre); the real rig is 0.32
# (4 cm from the workspace-side rail edge at 0.28). The robot root is shifted by the difference; the station is not moved.
MOUNT_Y = float(os.environ.get("YAM_MOUNT_Y", "0.32"))   # default = real rig (0.32); 0.34 = old, misaligned with the profile
ROBOT_POS = T_GEN + RZ @ np.array([0.0, MOUNT_Y - 0.34, 0.0])
BASE = {"left": to_gen([0.240, MOUNT_Y, 0.74]), "right": to_gen([-0.270, MOUNT_Y, 0.74])}   # at 0.34: (0.425,-0.015,.767), (0.935,-0.015,.767)
CAGE_X = (to_gen([0.76, 0, 0])[0], to_gen([-0.76, 0, 0])[0])     # inner faces of the corner posts
BACK_Y = to_gen([0, -0.36, 0])[1]                                  # inner face of the back profiles

_cam = json.load(open(os.environ.get("YAM_TOPCAM_JSON", f"{HERE}/topcam_booth.json")))
AV_POS = to_gen(_cam["pos"])
_w, _x, _y, _z = _cam["quat_wxyz_ros"]
_R = RZ @ Rot.from_quat([_x, _y, _z, _w]).as_matrix()
_q = Rot.from_matrix(_R).as_quat(); AV_Q = np.array([_q[3], _q[0], _q[1], _q[2]])
AV_F = float(_cam["f_px"])
TOP_K = [AV_F, 0.0, 320.0, 0.0, AV_F, 240.0, 0.0, 0.0, 1.0]
WB_CENTER = np.array(json.load(open(f"{HERE}/wb_center.json"))["wb_gain_linear_rgb"])   # (1, .716, .84)

LIB_EXTRA = {q["name"]: q for q in json.load(open(f"{HERE}/library_extra.json"))["parts"]} if os.path.exists(f"{HERE}/library_extra.json") else {}

LIGHT_POS, LIGHT_TILT = np.array([0.0, 0.45, 2.0]), 30.0       # booth frame, as in YAM_SNU_current_booth.usda


def world_cuboids(arm, Rb, Cuboid):
    """cuRobo obstacles in the arm base frame: table, back board, side boards."""
    B = BASE[arm]; out = []
    for name, c, dims_world in (("table", [0.665, 0.325, TABLE_Z - 0.0085], [1.60, 0.80, 0.017]),
                                ("back", [0.665, BACK_Y + 0.03, TABLE_Z + 0.5], [1.60, 0.02, 1.0]),
                                ("side_l", [CAGE_X[0] - 0.01, 0.325, TABLE_Z + 0.5], [0.02, 0.80, 1.0]),
                                ("side_r", [CAGE_X[1] + 0.01, 0.325, TABLE_Z + 0.5], [0.02, 0.80, 1.0])):
        cb = Rb.T @ (np.array(c) - B)
        # base frame axes: x_b = world y, y_b = -world x
        out.append(Cuboid(name=name, pose=list(cb) + [1, 0, 0, 0], dims=[dims_world[1], dims_world[0], dims_world[2]]))
    return out


def spawn_fixups(st, E, n):
    """per-env booth dome light off (dome lights are global; the scene keeps one at /World/light)."""
    from pxr import UsdLux
    for i in range(n):
        p = st.GetPrimAtPath(f"{E(i)}/YAM_SNU/lights/dome")
        if p.IsValid(): UsdLux.DomeLight(p).GetIntensityAttr().Set(0.0)


def apply_visual(st, E, draws, setmat):
    from pxr import UsdLux, Gf
    for i, d in enumerate(draws):
        setmat(f"{E(i)}/YAM_SNU/Looks/TableWood", d["table"]["color"], None, d["table"]["roughness"])
        setmat(f"{E(i)}/YAM_SNU/Looks/Aluminum_Profile", d["profile"]["color"], d["profile"]["metallic"], d["profile"]["roughness"])
        setmat(f"{E(i)}/YAM_SNU/Looks/WhiteBoard", d["board"]["color"], None, d["board"]["roughness"])
        setmat(f"{E(i)}/Object/Looks/mat", d["object_color"], None, d["object_roughness"])
        L = d["light"]; lp = st.GetPrimAtPath(f"{E(i)}/YAM_SNU/lights/ceiling"); r = UsdLux.RectLight(lp)
        r.GetIntensityAttr().Set(float(L["rect_intensity"]))
        r.GetEnableColorTemperatureAttr().Set(True); r.GetColorTemperatureAttr().Set(float(L["color_temperature"]))
        r.GetColorAttr().Set(Gf.Vec3f(*L["color"]))
        lp.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(LIGHT_POS + np.array([L["offset"][0], L["offset"][1], 0.0]))))
        lp.GetAttribute("xformOp:rotateX").Set(-float(L["tilt_deg"]))
    dome = UsdLux.DomeLight(st.GetPrimAtPath("/World/light"))   # one global dome: per round, from the first env's draw
    dome.GetIntensityAttr().Set(float(draws[0]["light"]["dome_intensity"])); dome.GetColorAttr().Set(Gf.Vec3f(*draws[0]["light"]["color"]))


def post(img, d, cam, rng_seed):
    """camera colour pipeline: white balance (around the real booth's cast), exposure, sensor noise. uint8 HxWx3."""
    p = d["camera"]["post"]
    g = np.asarray(p["wb_gain"]) * np.asarray(p["cam_gain"][cam])
    lin = (img.astype(np.float32) / 255.0) ** 2.2 * g * (2.0 ** p["ev"])
    out = np.clip(lin, 0, 1) ** (1 / 2.2) * 255.0
    if p["noise_sigma"] > 0:
        out = out + np.random.default_rng(rng_seed).normal(0, p["noise_sigma"], out.shape)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def post_torch(imgs, draws, cam, step):
    """post() for a batch on the GPU: imgs (N,H,W,3) uint8/float 0..255 -> float 0..255 tensor."""
    import torch
    dev = imgs.device
    g = torch.tensor([np.asarray(d["camera"]["post"]["wb_gain"]) * np.asarray(d["camera"]["post"]["cam_gain"][cam]) * 2.0 ** d["camera"]["post"]["ev"]
                      for d in draws], device=dev, dtype=torch.float32)[:, None, None, :]
    sig = torch.tensor([d["camera"]["post"]["noise_sigma"] for d in draws], device=dev, dtype=torch.float32)[:, None, None, None]
    lin = (imgs.float() / 255.0) ** 2.2 * g
    out = lin.clamp(0, 1) ** (1 / 2.2) * 255.0
    gen = torch.Generator(device=dev); gen.manual_seed(int(step))
    out = out + torch.randn(out.shape, device=dev, generator=gen) * sig
    return (out + 0.5).clamp(0, 255).floor()
