"""Closed-loop pi0.5 evaluation (openpi server given as --ckpt host:port) (derived from gen_batch.py). Parallel pick-data generation: N Isaac envs, each with its own library part, arm, and domain-randomization
draw (dr.py). cuRobo plan_grasp per env (in this process), then all envs execute in lockstep at 30 Hz and
record agentview / wrist_left / wrist_right + hitl-format low-dim per env into <out>/ep{idx:04d}/."""
import argparse, json, math, os, time
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--manifest", default="manifests/manifest_booth_smoke8.json"); p.add_argument("--start", type=int, default=0)
p.add_argument("--num_envs", type=int, default=4); p.add_argument("--out", default="episodes_dr")
p.add_argument("--robot_yml", default="yam_ultra_linear_cluster.yml"); p.add_argument("--gains", default="gains_final.json")
p.add_argument("--ckpt", required=True); p.add_argument("--max_frames", type=int, default=330); p.add_argument("--video_envs", type=int, default=8)
p.add_argument("--teacher", default=None, help="episode dir root: step the sim with the recorded expert actions, log policy error"); p.add_argument("--no_intr_dr", action="store_true"); p.add_argument("--n_action_steps", type=int, default=None); p.add_argument("--temporal_ensemble", type=float, default=None); p.add_argument("--exec_mode", default="naive", choices=["naive", "blend", "rtc"]); p.add_argument("--sim_delay", type=int, default=0); p.add_argument("--blend_n", type=int, default=8)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
import sys as _sys
if a.temporal_ensemble is not None and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "NO_TE")):
    print("TE_SKIPPED (NO_TE flag)", flush=True); _sys.exit(0)
app = AppLauncher(a).app
import sys, traceback
sys.excepthook = lambda *e: (traceback.print_exception(*e), sys.stdout.flush(), os._exit(1))
import numpy as np, torch, trimesh, imageio.v2 as imageio
from scipy.spatial.transform import Rotation as Rot
import omni.usd
from pxr import UsdLux, UsdShade, UsdGeom, Gf
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms, quat_mul, quat_from_euler_xyz
import yam_real2sim as Y, dr

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = json.load(open(a.manifest))[a.start:a.start + a.num_envs]; N = len(MAN)
GRASPABLE = {o["name"]: o for o in json.load(open(f"{HERE}/graspable_objects.json"))}
LIB = {q["name"]: q for q in json.load(open(f"{HERE}/assets/library.json"))["parts"]}
BUILD = f"{HERE}/assets/build"
TABLE_Z, RAIL_TOP, STROKE = 0.737, 0.767, Y.GRIP_STROKE
BASE = {"left": np.array([0.37, -0.015, RAIL_TOP]), "right": np.array([0.99, -0.015, RAIL_TOP])}
Rb = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
WR_POS, WR_ROT = np.array([0.0, -0.07043, 0.07701]), np.array([0.97630, -0.21644, 0.0, 0.0])   # wxyz, ROS optical
AV_POS, AV_Q = np.array([0.68, -0.1815, 1.7213]), np.array([-0.25882, 0.96593, 0.0, 0.0])
BOOTH = None
if os.environ.get("YAM_BOOTH"):   # YAM_SNU_current booth (booth.py): scene spawned into this pipeline's frame
    import booth as BOOTH
    TABLE_Z, RAIL_TOP, BASE, AV_POS, AV_Q = BOOTH.TABLE_Z, BOOTH.RAIL_TOP, BOOTH.BASE, BOOTH.AV_POS, BOOTH.AV_Q
    LIB.update(BOOTH.LIB_EXTRA)
D405_F = 1.88

# ---------------- per-env draws
draws = []
for m in MAN:
    d = dr.sample(np.random.default_rng(m["seed"]), m["arm"], GRASPABLE[m["part"]]); d["episode"] = m["episode"]; d["part"] = m["part"]
    if a.no_intr_dr:   # diagnostic: nominal intrinsics for every camera
        d["camera"].update(agentview_fov_scale=1.0, agentview_pp_shift_px=[0.0, 0.0], wrist_fov_scale=1.0, wrist_pp_shift_px=[0.0, 0.0])
    draws.append(d)

def cam_cfg(path, pos=(0, 0, 0), rot=(1, 0, 0, 0), K=None):
    return TiledCameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"],
                          spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(intrinsic_matrix=K or Y.D405_K, width=640, height=480,
                                                                                 focal_length=D405_F, clipping_range=(0.02, 10.0)),
                          offset=TiledCameraCfg.OffsetCfg(pos=tuple(pos), rot=tuple(rot), convention="ros"))
robot_cfg = Y.YAM_BIMANUAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
if BOOTH:
    robot_cfg = robot_cfg.replace(spawn=robot_cfg.spawn.replace(usd_path=BOOTH.ROBOT_USD),
                                  init_state=robot_cfg.init_state.replace(pos=tuple(BOOTH.ROBOT_POS), rot=BOOTH.Q_GEN))
g = json.load(open(a.gains))
import re
for prop in ("stiffness", "damping"):
    for jn, val in g[prop].items():
        owner = [x for x in robot_cfg.actuators.values() if any(re.fullmatch(e, jn) for e in x.joint_names_expr)][0]
        cur = getattr(owner, prop); cur = {k: v for k, v in (cur.items() if isinstance(cur, dict) else []) if not any(ch in k for ch in "()[]|.*")}
        cur[jn] = float(val); setattr(owner, prop, cur)

@configclass
class SceneCfg(InteractiveSceneCfg):
    robot = robot_cfg
    station = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/YAM_SNU", spawn=sim_utils.UsdFileCfg(usd_path=BOOTH.STATION_USD if BOOTH else Y.STATION_USD),
                           init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(BOOTH.T_GEN), rot=BOOTH.Q_GEN) if BOOTH else AssetBaseCfg.InitialStateCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0) if BOOTH else (1.0, 0.78, 0.88), intensity=400.0 if BOOTH else 60.0))
    obj = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object",
                         spawn=sim_utils.MultiUsdFileCfg(usd_path=[os.path.abspath(f"{HERE}/objects/{m['part']}.usda") for m in MAN], random_choice=False),
                         init_state=RigidObjectCfg.InitialStateCfg(pos=(0.68, 0.35, 0.9)))
    agentview = cam_cfg("{ENV_REGEX_NS}/top_cam", K=BOOTH.TOP_K if BOOTH else None)
    wrist_left = cam_cfg("{ENV_REGEX_NS}/Robot/left_gripper/wrist_cam", WR_POS, WR_ROT)
    wrist_right = cam_cfg("{ENV_REGEX_NS}/Robot/right_gripper/wrist_cam", WR_POS, WR_ROT)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, render_interval=4))
scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=12.0, replicate_physics=False))
st = omni.usd.get_context().get_stage()
def E(i): return f"/World/envs/env_{i}"
def qmul(q1, q2):
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
def eul_q(deg):
    q = Rot.from_euler("xyz", np.radians(deg)).as_quat(); return np.array([q[3], q[0], q[1], q[2]])
# ---------------- spawn-time DR (USD): object scale, wrist camera mount, intrinsics, materials, lights
for i, d in enumerate(draws):
    op = st.GetPrimAtPath(f"{E(i)}/Object")
    UsdGeom.Xformable(op).GetOrderedXformOps()  # ensure
    sa = op.GetAttribute("xformOp:scale")
    if sa: sa.Set(Gf.Vec3f(*([d["object"]["scale"]] * 3)))
    else: UsdGeom.Xformable(op).AddScaleOp().Set(Gf.Vec3f(*([d["object"]["scale"]] * 3)))
    c = d["camera"]
    for side in ("left", "right"):
        cp = st.GetPrimAtPath(f"{E(i)}/Robot/{side}_gripper/wrist_cam")
        # the sensor applies the ROS->USD conversion on its offset; perturb the mount in the gripper frame
        cp_t = cp.GetAttribute("xformOp:translate"); cp_o = cp.GetAttribute("xformOp:orient")
        if cp_t: cp_t.Set(Gf.Vec3d(*(np.array(cp_t.Get()) + np.array(c["wrist_pos_noise"]))))
        if cp_o:
            q0 = cp_o.Get(); q = qmul(np.array([q0.GetReal(), *q0.GetImaginary()]), eul_q(c["wrist_rot_noise_deg"]))
            cp_o.Set(type(q0)(float(q[0]), *map(float, q[1:])))
        cam = UsdGeom.Camera(cp); f = cam.GetFocalLengthAttr().Get(); ha = cam.GetHorizontalApertureAttr().Get()
        cam.GetFocalLengthAttr().Set(f * c["wrist_fov_scale"])
        cam.GetHorizontalApertureOffsetAttr().Set(c["wrist_pp_shift_px"][0] * ha / 640); cam.GetVerticalApertureOffsetAttr().Set(c["wrist_pp_shift_px"][1] * ha / 640)
    cam = UsdGeom.Camera(st.GetPrimAtPath(f"{E(i)}/top_cam")); f = cam.GetFocalLengthAttr().Get(); ha = cam.GetHorizontalApertureAttr().Get()
    cam.GetFocalLengthAttr().Set(f * c["agentview_fov_scale"])
    cam.GetHorizontalApertureOffsetAttr().Set(c["agentview_pp_shift_px"][0] * ha / 640); cam.GetVerticalApertureOffsetAttr().Set(c["agentview_pp_shift_px"][1] * ha / 640)
    if st.GetPrimAtPath(f"{E(i)}/YAM_SNU/camera_stand/top_camera/d405_mesh").IsValid():
        UsdGeom.Imageable(st.GetPrimAtPath(f"{E(i)}/YAM_SNU/camera_stand/top_camera/d405_mesh")).MakeInvisible()
    def setmat(path, color=None, metallic=None, rough=None):
        for ch in st.GetPrimAtPath(path).GetChildren():
            sh = UsdShade.Shader(ch)
            for names, v in ((("diffuseColor", "diffuse_color_constant"), color), (("metallic", "metallic_constant"), metallic),
                             (("roughness", "reflection_roughness_constant"), rough)):
                if v is None: continue
                for nme in names:
                    inp = sh.GetInput(nme)
                    if inp: inp.Set(Gf.Vec3f(*v) if isinstance(v, (list, tuple)) else float(v))
    if BOOTH: continue   # booth visuals are applied after the loop (booth.apply_visual)
    setmat(f"{E(i)}/YAM_SNU/Looks/TableTop_WhiteMatte", d["table"]["color"], None, d["table"]["roughness"])
    setmat(f"{E(i)}/YAM_SNU/Looks/Aluminum_Profile", d["profile"]["color"], d["profile"]["metallic"], d["profile"]["roughness"])
    setmat(f"{E(i)}/Object/Looks/mat", d["object_color"])
    L = d["light"]; disk = UsdLux.DiskLight(st.GetPrimAtPath(f"{E(i)}/YAM_SNU/DiskLight"))
    disk.GetIntensityAttr().Set(L["disk_intensity"]); disk.GetEnableColorTemperatureAttr().Set(True)
    disk.GetColorTemperatureAttr().Set(float(L["color_temperature"]))
    disk.GetColorAttr().Set(Gf.Vec3f(*[cc * t for cc, t in zip(L["color"], (1.0, 0.78, 0.88))]))
    disk.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.7 + L["disk_offset"][0], 0.38 + L["disk_offset"][1], 1.867))
if BOOTH: BOOTH.spawn_fixups(st, E, N); BOOTH.apply_visual(st, E, draws, setmat)
sim.reset()
robot, obj = scene["robot"], scene["obj"]; dev = sim.device; J = robot.joint_names; origins = scene.env_origins
arm_idx = {s: [J.index(f"{s}_joint{k}") for k in range(1, 7)] for s in ("left", "right")}
jaw_idx = {s: [J.index(f"{s}_joint7"), J.index(f"{s}_joint8")] for s in ("left", "right")}
base_b = {s: robot.body_names.index(f"{s}_base") for s in ("left", "right")}
eef_b = {s: robot.body_names.index(f"{s}_eef") for s in ("left", "right")}
ALL = torch.arange(N, device=dev)
# ---------------- runtime physics DR
K0 = robot.data.joint_stiffness.clone(); D0 = robot.data.joint_damping.clone()
for i, d in enumerate(draws):
    K0[i] *= d["robot"]["kp_scale"]; D0[i] *= d["robot"]["kd_scale"]
robot.write_joint_stiffness_to_sim(K0); robot.write_joint_damping_to_sim(D0)
mat = robot.root_physx_view.get_material_properties()
for i, d in enumerate(draws):
    mat[i, :, 0] = d["robot"]["pad_static_friction"]; mat[i, :, 1] = d["robot"]["pad_dynamic_friction"]
robot.root_physx_view.set_material_properties(mat, ALL.cpu())
om = obj.root_physx_view.get_material_properties(); ms = obj.root_physx_view.get_masses(); cm = obj.root_physx_view.get_coms()
for i, d in enumerate(draws):
    o = d["object"]; om[i, :, 0] = o["static_friction"]; om[i, :, 1] = o["dynamic_friction"]; om[i, :, 2] = o["restitution"]
    ms[i] = o["mass_kg"]; cm[i, :3] += torch.tensor(o["com_offset"])
obj.root_physx_view.set_material_properties(om, ALL.cpu()); obj.root_physx_view.set_masses(ms, ALL.cpu()); obj.root_physx_view.set_coms(cm, ALL.cpu())
# agentview extrinsics
pos = torch.tensor(np.stack([AV_POS + np.array(d["camera"]["agentview_pos_noise"]) for d in draws]), device=dev, dtype=torch.float32) + origins
q = torch.tensor(np.stack([qmul(AV_Q, eul_q(d["camera"]["agentview_rot_noise_deg"])) for d in draws]), device=dev, dtype=torch.float32)
scene["agentview"].set_world_poses(pos, q, convention="ros")
# ---------------- initial state: object pose, joints
obj_q, obj_p = [], []
for i, d in enumerate(draws):
    o = d["object"]; rest = LIB[d["part"]]["rests"][o["rest"]]
    Rq = Rot.from_euler("z", o["yaw_deg"], degrees=True) * Rot.from_quat(rest["quat_xyzw"]); qx, qy, qz, qw = Rq.as_quat()
    obj_q.append([qw, qx, qy, qz]); obj_p.append([o["xy"][0], o["xy"][1], TABLE_Z + rest["height"] * o["scale"] + 0.002])
pose = torch.cat([torch.tensor(obj_p, device=dev) + origins, torch.tensor(obj_q, device=dev)], 1).float()
obj.write_root_pose_to_sim(pose); obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
qj = torch.zeros_like(robot.data.joint_pos)
for i, d in enumerate(draws):
    for k in range(6):
        jl = robot.data.joint_pos_limits[i, arm_idx[d["arm"]][k]]
        qj[i, arm_idx[d["arm"]][k]] = float(np.clip(d["robot"]["init_joint_noise"][k], float(jl[0]) + 0.02, float(jl[1]) - 0.02))
robot.write_joint_state_to_sim(qj, torch.zeros_like(qj)); robot.set_joint_position_target(qj)
for _ in range(90):
    scene.write_data_to_sim(); sim.step(render=False); scene.update(1 / 120)

# ---------------- pi0.5 policy rollout via openpi websocket server (closed loop, 30 Hz)
import cv2, types
from openpi_client import websocket_client_policy as _wcp
_cfg = types.SimpleNamespace(n_action_steps=a.n_action_steps or 25, temporal_ensemble_coeff=None)
assert _cfg.n_action_steps + a.sim_delay <= 50 and a.sim_delay < _cfg.n_action_steps, "need n_action_steps + sim_delay <= 50"
print("PI05_EXEC n_action_steps", _cfg.n_action_steps, "exec_mode", a.exec_mode, "sim_delay", a.sim_delay, "blend_n", a.blend_n, "server", a.ckpt, flush=True)
_host, _port = a.ckpt.split(":")
client = _wcp.WebsocketClientPolicy(host=_host, port=int(_port))
import re as _re
def task_of(d):
    kind = _re.sub(r"[0-9_]+$|_[lr]$", "", d["part"].split("__")[-1]).replace("_", " ")
    return f"pick up the {kind} with the {d['arm']} arm"
tasks = [task_of(d) for d in draws]
tgts = []; qs = []
delay = np.array([d["robot"]["action_delay"] for d in draws]); hist = []
EXP = None
if a.teacher:
    EXP = []
    for d in draws:
        A_ = np.load(f"{a.teacher}/ep{d['episode']:04d}/lowdim.npz")["action"]; EXP.append(A_)
    a.max_frames = min(a.max_frames, min(len(x) for x in EXP)); TF_ERR = []
z0 = (obj.data.root_pos_w[:, 2] - origins[:, 2]).clone(); zmax = z0.clone()
os.makedirs(a.out, exist_ok=True)
VW = {i: imageio.get_writer(f"{a.out}/ep{draws[i]['episode']:04d}_{draws[i]['arm']}.mp4", fps=30, codec="libx264", quality=7, macro_block_size=1)
      for i in range(min(N, a.video_envs))}
if os.environ.get("CAMDBG"):
    from isaaclab.sim.utils import find_matching_prim_paths
    xc = omni.usd.get_world_transform_matrix if hasattr(omni.usd, "get_world_transform_matrix") else None
    print("CAMDBG view prims", scene["agentview"]._view.prim_paths if hasattr(scene["agentview"]._view, "prim_paths") else "?", flush=True)
    for i in range(N):
        m = omni.usd.get_world_transform_matrix(st.GetPrimAtPath(f"{E(i)}/top_cam"))
        print(f"CAMDBG env{i} ep{draws[i]['episode']} want={(pos[i]-origins[i]).cpu().numpy().round(4)} sensor={(scene['agentview'].data.pos_w[i]-origins[i]).cpu().numpy().round(4)} usd={np.array(m.ExtractTranslation()).round(4) - origins[i].cpu().numpy().round(4)} origin={origins[i].cpu().numpy().round(2)}", flush=True)
        Rm = np.array(m.ExtractRotationMatrix()); fwd = -Rm[2]   # USD camera looks along -z (row-vector convention)
        print(f"CAMDBG env{i} want_q={q[i].cpu().numpy().round(4)} usd_fwd={fwd.round(4)} usd_up={Rm[1].round(4)}", flush=True)
for _ in range(8):   # warm up the RTX cameras so the first observation is a real frame
    sim.step(render=True); scene.update(1 / 120)
t0 = time.time()
with torch.inference_mode():
    for t in range(a.max_frames):
        qa, qd, tau = robot.data.joint_pos, robot.data.joint_vel, robot.data.applied_torque
        st_ = []
        for s_ in ("left", "right"):
            st_ += [qa[:, arm_idx[s_]], (qa[:, jaw_idx[s_][0]] / STROKE)[:, None], qd[:, arm_idx[s_]], (qd[:, jaw_idx[s_][0]] / STROKE)[:, None],
                    tau[:, arm_idx[s_]], tau[:, jaw_idx[s_][0]][:, None]]
        state = torch.cat(st_, 1).float()
        imgs = {k: scene[k].data.output["rgb"][..., :3] for k in ("agentview", "wrist_left", "wrist_right")}
        if BOOTH: imgs = {k: BOOTH.post_torch(v, draws, k, t * 7 + j) for j, (k, v) in enumerate(imgs.items())}   # same camera pipeline as the data
        batch = {"observation.state": state, "task": tasks}
        for k, v in imgs.items():
            batch[f"observation.images.{k}"] = v.permute(0, 3, 1, 2).float() / 255.0
        # replan every n_action_steps frames. The new chunk only takes over sim_delay frames later (emulated inference
        # latency); meanwhile the active chunk keeps running. exec_mode: naive = switch, blend = cross-fade the first
        # blend_n frames from the old to the new plan, rtc = server inpaints the new chunk onto the old plan.
        if t % _cfg.n_action_steps == 0:
            st_np = state.cpu().numpy(); im_np = {k: v.cpu().numpy().astype(np.uint8) for k, v in imgs.items()}
            CH = []; first = t == 0
            for i in range(N):
                obs = {"observation/state": st_np[i], "prompt": tasks[i]}
                for k in ("agentview", "wrist_left", "wrist_right"):
                    obs[f"observation/images/{k}"] = cv2.resize(im_np[k][i], (320, 240), interpolation=cv2.INTER_AREA)   # = training frame cache size
                if a.exec_mode == "rtc" and not first:
                    obs["rtc_prev"] = ACT_CH[i, t - ACT_BASE:].cpu().numpy(); obs["rtc_d"] = a.sim_delay; obs["rtc_s"] = _cfg.n_action_steps
                CH.append(np.asarray(client.infer(obs)["actions"])[:, :14])
            CH = torch.tensor(np.stack(CH), device=dev, dtype=torch.float32)   # (N, 50, 14) absolute, gripper 1=open
            if first: ACT_CH, ACT_BASE, OLD_CH, PEND = CH, t, None, None
            else: PEND = (CH, t, t + a.sim_delay)
        if PEND is not None and t >= PEND[2]:
            OLD_CH, OLD_BASE, SW = ACT_CH, ACT_BASE, t
            ACT_CH, ACT_BASE, PEND = PEND[0], PEND[1], None
        act = ACT_CH[:, t - ACT_BASE]
        if a.exec_mode == "blend" and OLD_CH is not None and t - SW < a.blend_n and t - OLD_BASE < OLD_CH.shape[1]:
            wb = (t - SW + 1) / (a.blend_n + 1)
            act = (1 - wb) * OLD_CH[:, t - OLD_BASE] + wb * act
        if EXP is not None:
            ex = torch.tensor(np.stack([x[t] for x in EXP]), device=dev, dtype=torch.float32)
            TF_ERR.append((act - ex).abs().cpu().numpy()); act = ex
        hist.append(act)
        for i in VW:
            fr = np.concatenate([imgs["agentview"][i].cpu().numpy(), imgs[f"wrist_{draws[i]['arm']}"][i].cpu().numpy()], 1).astype(np.uint8)
            VW[i].append_data(fr)
        tgt = robot.data.joint_pos_target.clone()
        for i in range(N):
            A = hist[max(0, len(hist) - 1 - int(delay[i]))][i]
            for s_, o in (("left", 0), ("right", 7)):
                tgt[i, arm_idx[s_]] = A[o:o + 6]; tgt[i, jaw_idx[s_]] = A[o + 6].clamp(0, 1) * STROKE
        tgts.append(tgt.clone()); qs.append(qa.clone())
        robot.set_joint_position_target(tgt)
        for k in range(4):
            scene.write_data_to_sim(); sim.step(render=(k == 3)); scene.update(1 / 120)
        zmax = torch.maximum(zmax, obj.data.root_pos_w[:, 2] - origins[:, 2])
        if t % 60 == 0: print(f"STEP {t}/{a.max_frames} {time.time() - t0:.0f}s", flush=True)
for w in VW.values(): w.close()
if EXP is not None:
    E_ = np.stack(TF_ERR)  # (T, N, 14)
    act_arm = np.array([7 if d["arm"] == "right" else 0 for d in draws])
    ea = np.stack([E_[:, i, act_arm[i]:act_arm[i] + 6] for i in range(N)], 1)
    print("TF_ERR_DEG mean per joint", np.round(np.degrees(ea.mean((0, 1))), 2), "overall", round(float(np.degrees(ea.mean())), 2))
    for t0_ in range(0, E_.shape[0], 30): print(f"TF_ERR_DEG t{t0_}-{t0_+29}", round(float(np.degrees(ea[t0_:t0_+30].mean())), 2))
zend = obj.data.root_pos_w[:, 2] - origins[:, 2]
res = []
for i, d in enumerate(draws):
    lift_end, lift_max = float(zend[i] - z0[i]), float(zmax[i] - z0[i])
    r = {"episode": d["episode"], "arm": d["arm"], "part": d["part"], "task": tasks[i], "lift_end_m": round(lift_end, 3),
         "lift_max_m": round(lift_max, 3), "success": lift_end > 0.05, "table": d["table"]["kind"], "xy": d["object"]["xy"]}
    res.append(r); print("EVAL", json.dumps(r), flush=True)
json.dump(res, open(f"{a.out}/results_{a.start}.json", "w"), indent=1)
ok = sum(r["success"] for r in res)
# smoothness: per-frame change of the commanded arm-joint targets (deg) of the active arm
T = torch.stack(tgts)                                                     # (F, N, J)
idx = torch.tensor([arm_idx["left"] if d["arm"] == "left" else arm_idx["right"] for d in draws], device=T.device)  # (N, 6)
Ta = torch.gather(T, 2, idx[None].expand(T.shape[0], -1, -1))
dq = (Ta[1:] - Ta[:-1]).abs().amax(-1) * 57.2958                          # (F-1, N) max joint jump per frame, deg
k = _cfg.n_action_steps; fr = torch.arange(1, T.shape[0], device=T.device)
dl = torch.tensor(delay, device=T.device)
bnd = ((fr[:, None] - dl[None] - a.sim_delay) % k == 0) & (fr[:, None] >= k) if k > 1 else torch.zeros_like(dq, dtype=torch.bool)  # chunk switch per env (after its delay)
msg = f"mean={dq.mean():.2f}deg p99={dq.flatten().quantile(0.99):.2f}deg max={dq.max():.2f}deg"
if bnd.any(): msg += f" boundary_mean={dq[bnd].mean():.2f}deg within_mean={dq[~bnd].mean():.2f}deg"
print("JERK", msg, flush=True)
torch.save(T.cpu(), f"{a.out}/targets_{a.start}.pt"); torch.save(torch.stack(qs).cpu(), f"{a.out}/qpos_{a.start}.pt"); torch.save(torch.stack(hist).cpu(), f"{a.out}/acts_{a.start}.pt")
print(f"EVAL_DONE envs={N} success={ok}/{N} left={sum(r['success'] for r in res if r['arm']=='left')}/{sum(r['arm']=='left' for r in res)} right={sum(r['success'] for r in res if r['arm']=='right')}/{sum(r['arm']=='right' for r in res)}", flush=True)
os._exit(0)
