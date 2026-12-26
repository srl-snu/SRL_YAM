"""[loop version: one Isaac/cuRobo process runs --rounds rounds of --num_envs episodes; between rounds the envs are reset and every
runtime-changeable DR item is resampled. Object asset, object scale, camera intrinsics and wrist-camera mount are spawn-time (USD) and
stay at the round-0 draw of each env; the saved dr records the values actually used.]
Parallel pick-data generation: N Isaac envs, each with its own library part, arm, and domain-randomization
draw (dr.py). cuRobo plan_grasp per env (in this process), then all envs execute in lockstep at 30 Hz and
record agentview / wrist_left / wrist_right + hitl-format low-dim per env into <out>/ep{idx:04d}/."""
import argparse, json, math, os, time
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--manifest", default="manifests/manifest_booth_smoke8.json"); p.add_argument("--start", type=int, default=0)
p.add_argument("--num_envs", type=int, default=4); p.add_argument("--out", default="episodes_dr")
p.add_argument("--rounds", type=int, default=1)
p.add_argument("--robot_yml", default="yam_ultra_linear_cluster.yml"); p.add_argument("--gains", default="gains_final.json")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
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
MAN_ALL = json.load(open(a.manifest)); MAN = MAN_ALL[a.start:a.start + a.num_envs]; N = len(MAN)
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

def draw_round(r):
    rows = MAN_ALL[a.start + r * N:a.start + (r + 1) * N]
    if len(rows) < N: return None
    out = []
    for i, m in enumerate(rows):
        d = dr.sample(np.random.default_rng(m['seed']), m['arm'], GRASPABLE[m['part']]); d['episode'] = m['episode']; d['part'] = m['part']
        assert m['part'] == MAN[i]['part'], 'loop mode needs the same part per env slot in every round'
        if r > 0:   # spawn-time items keep the round-0 values
            d['object']['scale'] = draws0[i]['object']['scale']
            for k in ('wrist_pos_noise', 'wrist_rot_noise_deg', 'wrist_fov_scale', 'wrist_pp_shift_px', 'agentview_fov_scale', 'agentview_pp_shift_px'):
                d['camera'][k] = draws0[i]['camera'][k]
        out.append(d)
    return out
draws = draw_round(0); draws0 = draws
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
# ---------------- spawn-time DR (USD): object scale, wrist camera mount, intrinsics (fixed for all rounds)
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
def apply_visual(draws):   # materials and lights: USD attributes read live by the renderer, resampled every round
    if BOOTH: return BOOTH.apply_visual(st, E, draws, setmat)
    for i, d in enumerate(draws):
        setmat(f"{E(i)}/YAM_SNU/Looks/TableTop_WhiteMatte", d["table"]["color"], None, d["table"]["roughness"])
        setmat(f"{E(i)}/YAM_SNU/Looks/Aluminum_Profile", d["profile"]["color"], d["profile"]["metallic"], d["profile"]["roughness"])
        setmat(f"{E(i)}/Object/Looks/mat", d["object_color"])
        L = d["light"]; disk = UsdLux.DiskLight(st.GetPrimAtPath(f"{E(i)}/YAM_SNU/DiskLight"))
        disk.GetIntensityAttr().Set(L["disk_intensity"]); disk.GetEnableColorTemperatureAttr().Set(True)
        disk.GetColorTemperatureAttr().Set(float(L["color_temperature"]))
        disk.GetColorAttr().Set(Gf.Vec3f(*[cc * t for cc, t in zip(L["color"], (1.0, 0.78, 0.88))]))
        disk.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.7 + L["disk_offset"][0], 0.38 + L["disk_offset"][1], 1.867))
if BOOTH: BOOTH.spawn_fixups(st, E, N)
apply_visual(draws)
sim.reset()
robot, obj = scene["robot"], scene["obj"]; dev = sim.device; J = robot.joint_names; origins = scene.env_origins
arm_idx = {s: [J.index(f"{s}_joint{k}") for k in range(1, 7)] for s in ("left", "right")}
jaw_idx = {s: [J.index(f"{s}_joint7"), J.index(f"{s}_joint8")] for s in ("left", "right")}
base_b = {s: robot.body_names.index(f"{s}_base") for s in ("left", "right")}
eef_b = {s: robot.body_names.index(f"{s}_eef") for s in ("left", "right")}
ALL = torch.arange(N, device=dev)
from curobo.geom.types import WorldConfig, Cuboid, Mesh
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import JointState, RobotConfig
from curobo.util_file import load_yaml
import os as _os, sys as _sys
if _os.environ.get('YAM_DEPS_FIRST'):
    _sys.path.insert(0, _os.environ['YAM_DEPS_FIRST'])
    [_sys.modules.pop(_m) for _m in list(_sys.modules) if _m == 'networkx' or _m.startswith('networkx.')]
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
tdev = TensorDeviceType()
rcfg = RobotConfig.from_dict(load_yaml(a.robot_yml)["robot_cfg"], tdev)
def R_to_wxyz(R):
    x, y, z, w = Rot.from_matrix(R).as_quat(); return [w, x, y, z]
def world_for(arm, mesh=None):
    B = BASE[arm]; table_c = Rb.T @ (np.array([0.68, 0.36, TABLE_Z - 0.0085]) - B)
    cub = BOOTH.world_cuboids(arm, Rb, Cuboid) if BOOTH else [Cuboid(name="table", pose=list(table_c) + [1, 0, 0, 0], dims=[0.80, 1.40, 0.017])]
    return WorldConfig(cuboid=cub,
                       mesh=[mesh] if mesh is not None else [])
MG = {}
for arm in ("left", "right"):
    MG[arm] = MotionGen(MotionGenConfig.load_from_robot_config(rcfg, world_for(arm), tdev, interpolation_dt=1 / 30,
                        num_trajopt_seeds=12, num_graph_seeds=12, use_cuda_graph=False, collision_activation_distance=0.01,
                        collision_cache={"obb": 4, "mesh": 4}))
    MG[arm].warmup(enable_graph=True, warmup_js_trajopt=False)
KBASE = robot.data.joint_stiffness.clone(); DBASE = robot.data.joint_damping.clone(); CMBASE = obj.root_physx_view.get_coms().clone()
round_i = 0
while draws is not None:
    print(f'ROUND {round_i} episodes {draws[0]["episode"]}..{draws[-1]["episode"]}', flush=True)
    if round_i > 0: apply_visual(draws)
    # ---------------- runtime physics DR
    K0 = KBASE.clone(); D0 = DBASE.clone()
    for i, d in enumerate(draws):
        K0[i] *= d["robot"]["kp_scale"]; D0[i] *= d["robot"]["kd_scale"]
    robot.write_joint_stiffness_to_sim(K0); robot.write_joint_damping_to_sim(D0)
    mat = robot.root_physx_view.get_material_properties()
    for i, d in enumerate(draws):
        mat[i, :, 0] = d["robot"]["pad_static_friction"]; mat[i, :, 1] = d["robot"]["pad_dynamic_friction"]
    robot.root_physx_view.set_material_properties(mat, ALL.cpu())
    om = obj.root_physx_view.get_material_properties(); ms = obj.root_physx_view.get_masses(); cm = CMBASE.clone()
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
    for _ in range(8):   # render with the new camera pose so the first recorded frame is valid (was a stale frame before)
        scene.write_data_to_sim(); sim.step(render=True); scene.update(1 / 120)
    obj_now_p = (obj.data.root_pos_w - origins).cpu().numpy(); obj_now_q = obj.data.root_quat_w.cpu().numpy()
    plans = []
    for i, d in enumerate(draws):
        arm = d["arm"]; B = BASE[arm]; s = d["object"]["scale"]; part = d["part"]
        mesh_w = trimesh.load(f"{BUILD}/{GRASPABLE[part]['set']}/{part}/urdf/slot0.obj", force="mesh"); mesh_w.apply_scale(s)
        Rw = Rot.from_quat(np.r_[obj_now_q[i][1:], obj_now_q[i][0]]).as_matrix(); pw = obj_now_p[i]
        V = (Rw @ mesh_w.convex_hull.vertices.T).T + pw
        top = V[:, 2].max(); h = top - TABLE_Z; tcp_h = max(0.012, h - 0.045)
        # cross-section where the 22 mm finger pads close (tcp .. tcp+25 mm): grasp at its centre, across its narrow width
        S = (Rw @ trimesh.sample.sample_surface(mesh_w, 20000, seed=0)[0].T).T + pw
        band = S[(S[:, 2] >= TABLE_Z + tcp_h - 0.002) & (S[:, 2] <= TABLE_Z + tcp_h + 0.025)]
        if len(band) < 50: band = S
        cands = []
        for th in np.radians(np.arange(0, 180, 15)):
            u = np.array([math.cos(th), math.sin(th)]); v = np.array([-math.sin(th), math.cos(th)])
            pu, pv = band[:, :2] @ u, band[:, :2] @ v
            w = np.ptp(pu)
            if w <= 0.085:
                c = u * (pu.min() + pu.max()) / 2 + v * (pv.min() + pv.max()) / 2   # centre of the band's extent in (u, v)
                cands.append((w, th, c))
        cands = sorted(cands, key=lambda x: x[0])[:6]
        if not cands:
            plans.append(None); print(f"PLAN env{i} ep{d['episode']} {part}: no direction fits the jaws", flush=True); continue
        grasps = []
        for w, th, c in cands:
            for flip in (0.0, math.pi):
                R_w = Rot.from_euler("z", th + flip).as_matrix() @ np.diag([1.0, -1.0, -1.0])
                grasps.append(list(Rb.T @ (np.array([c[0], c[1], TABLE_Z + tcp_h]) - B)) + R_to_wxyz(Rb.T @ R_w))
        mesh = Mesh(name=f"obj_r{round_i}_env{i}", vertices=((Rb.T @ (V - B).T).T).tolist(), faces=mesh_w.convex_hull.faces.tolist(), pose=[0, 0, 0, 1, 0, 0, 0])
        MG[arm].update_world(world_for(arm, mesh))
        q0 = robot.data.joint_pos[i, arm_idx[arm]].unsqueeze(0).to(tdev.device)
        gp = Pose(torch.tensor([[gg[:3] for gg in grasps]], **tdev.as_torch_dict()), torch.tensor([[gg[3:] for gg in grasps]], **tdev.as_torch_dict()))
        t0 = time.time()
        for lift_h in (0.15, 0.10, 0.06):
            res = MG[arm].plan_grasp(JointState.from_position(q0, joint_names=[f"joint{k}" for k in range(1, 7)]), gp,
                                     MotionGenPlanConfig(max_attempts=6, time_dilation_factor=0.6, enable_graph=True),
                                     grasp_approach_offset=Pose.from_list([0, 0, -(0.10 if h < 0.10 else 0.06), 1, 0, 0, 0], tdev),
                                     retract_offset=Pose.from_list([0, 0, lift_h, 1, 0, 0, 0], tdev), retract_constraint_in_goal_frame=False,
                                     disable_collision_links=["tip_left", "tip_right", "gripper", "tcp"])
            if res.success.item() or "Retract" not in str(res.status): break
        ok = bool(res.success.item())
        if not ok:
            v, stt = MG[arm].check_start_state(JointState.from_position(q0, joint_names=[f"joint{k}" for k in range(1, 7)]))
            print(f"  DEBUG env{i} status={res.status} start_valid={v} {stt} obj_xy={d['object']['xy']} q0={q0.cpu().numpy().round(3)}", flush=True)
        print(f"PLAN env{i} ep{d['episode']} {arm} {part} ok={ok} cands={len(grasps)} h={h:.3f} {time.time() - t0:.1f}s", flush=True)
        if not ok:
            plans.append(None); continue
        trj = lambda t: t.position.squeeze().cpu().numpy().reshape(-1, t.position.shape[-1])[:, :6]
        plans.append({"approach": trj(res.grasp_interpolated_trajectory), "lift": trj(res.retract_interpolated_trajectory),
                      "grasp_pose_base": grasps[int(res.goalset_index.item())], "tcp_h": tcp_h, "obj_h": h, "lift_h": lift_h})

    # ---------------- action timelines (30 Hz): [L j1-6, L g, R j1-6, R g]
    acts, lens = [], []
    for i, (d, pl) in enumerate(zip(draws, plans)):
        arm = d["arm"]; off = 0 if arm == "left" else 7; other = 7 - off
        q_init = robot.data.joint_pos[i, arm_idx[arm]].cpu().numpy()
        if pl is None:
            A = np.zeros((1, 14)); A[0, off:off + 6] = q_init; acts.append(A); lens.append(0); continue
        ap, lf = pl["approach"], pl["lift"]; seq_q, seq_g = [], []
        def add(qs, gs): seq_q.extend(list(qs)); seq_g.extend(list(gs))
        add(np.repeat(q_init[None], 15, 0), np.zeros(15))
        add(ap, np.clip(np.arange(len(ap)) / 15.0, 0, 1)); add(np.repeat(ap[-1:], 10, 0), np.ones(10))
        add(np.repeat(ap[-1:], 25, 0), np.r_[np.linspace(1, 0, 15), np.zeros(10)])
        add(lf, np.zeros(len(lf))); add(np.repeat(lf[-1:], 25, 0), np.zeros(25))
        A = np.zeros((len(seq_q), 14), np.float32); A[:, off:off + 6] = np.array(seq_q); A[:, off + 6] = np.array(seq_g)
        oq = robot.data.joint_pos[i, arm_idx["left" if arm == "right" else "right"]].cpu().numpy(); A[:, other:other + 6] = oq
        acts.append(A); lens.append(len(A))
    T = max(lens) if max(lens) > 0 else 0
    print(f"EXEC envs={N} planned={sum(l > 0 for l in lens)} T={T}", flush=True)
    for i in range(N):
        if len(acts[i]) < T: acts[i] = np.vstack([acts[i], np.repeat(acts[i][-1:], T - len(acts[i]), 0)])
    ACT = np.stack(acts) if T else None
    delay = np.array([d["robot"]["action_delay"] for d in draws])
    os.makedirs(a.out, exist_ok=True)
    outd = [f"{a.out}/ep{d['episode']:04d}" for d in draws]
    W = {}
    for i in range(N):
        if lens[i]:
            os.makedirs(outd[i], exist_ok=True)
            W[i] = {k: imageio.get_writer(f"{outd[i]}/{k}.mp4", fps=30, codec="libx264", quality=int(os.environ.get("GEN_VIDEO_Q", "9")), macro_block_size=1, **({"ffmpeg_params": ["-preset", os.environ["GEN_X264_PRESET"]]} if os.environ.get("GEN_X264_PRESET") else {})) for k in ("agentview", "wrist_left", "wrist_right")}
    rec = [{k: [] for k in ("observation.state", "observation.eef", "observation.leader", "observation.control_mode", "action")} for _ in range(N)]
    z0 = obj.data.root_pos_w[:, 2].clone(); objz = [[] for _ in range(N)]
    t0 = time.time()
    with torch.no_grad():   # not inference_mode: its tensors cannot be reset in-place in the next round
        for t in range(T):
            qa, qd, tau = robot.data.joint_pos, robot.data.joint_vel, robot.data.applied_torque
            POSTGPU = bool(BOOTH) and bool(os.environ.get("GEN_POST_GPU"))
            if POSTGPU:   # same colour pipeline as BOOTH.post, batched on the GPU (as in eval_pi05/eval_act)
                cams = {k: BOOTH.post_torch(scene[k].data.output["rgb"][..., :3], draws, k, t * 7 + j).to(torch.uint8).cpu().numpy() for j, k in enumerate(("agentview", "wrist_left", "wrist_right"))}
            else:
                cams = {k: scene[k].data.output["rgb"][..., :3].cpu().numpy().astype(np.uint8) for k in ("agentview", "wrist_left", "wrist_right")}
            eef = {}
            for s in ("left", "right"):
                ep, eq = subtract_frame_transforms(robot.data.body_pos_w[:, base_b[s]], robot.data.body_quat_w[:, base_b[s]],
                                                   robot.data.body_pos_w[:, eef_b[s]], robot.data.body_quat_w[:, eef_b[s]])
                eef[s] = torch.cat([ep, eq], 1).cpu().numpy()
            qa_, qd_, tau_ = qa.cpu().numpy(), qd.cpu().numpy(), tau.cpu().numpy()
            for i in range(N):
                if t >= lens[i]: continue
                st_ = []
                for s in ("left", "right"):
                    st_ += qa_[i, arm_idx[s]].tolist() + [qa_[i, jaw_idx[s][0]] / STROKE] + qd_[i, arm_idx[s]].tolist() + [qd_[i, jaw_idx[s][0]] / STROKE] \
                           + tau_[i, arm_idx[s]].tolist() + [tau_[i, jaw_idx[s][0]]]
                rec[i]["observation.state"].append(st_); rec[i]["observation.eef"].append(eef["left"][i].tolist() + eef["right"][i].tolist())
                rec[i]["observation.leader"].append(ACT[i, t, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].tolist())
                rec[i]["observation.control_mode"].append([0.0]); rec[i]["action"].append(ACT[i, t].tolist())
                for k in W[i]: W[i][k].append_data(BOOTH.post(cams[k][i], d_ := draws[i], k, d_["episode"] * 1000 + t) if (BOOTH and not POSTGPU) else cams[k][i])
                objz[i].append(float(obj.data.root_pos_w[i, 2] - origins[i, 2]))
            # command delayed by d frames (actuation latency); the recorded action is the commanded one
            tgt = robot.data.joint_pos_target.clone()
            for i in range(N):
                if not lens[i]: continue
                A = ACT[i, max(0, t - delay[i])]
                for s, o in (("left", 0), ("right", 7)):
                    tgt[i, arm_idx[s]] = torch.tensor(A[o:o + 6], device=dev, dtype=tgt.dtype); tgt[i, jaw_idx[s]] = float(A[o + 6]) * STROKE
            robot.set_joint_position_target(tgt)
            for k in range(4):
                scene.write_data_to_sim(); sim.step(render=(k == 3)); scene.update(1 / 120)
            if t % 50 == 0: print(f"STEP {t}/{T} {time.time() - t0:.0f}s", flush=True)
    ok_n = 0
    for i, d in enumerate(draws):
        if not lens[i]:
            json.dump({"episode": d["episode"], "planned": False, "dr": d}, open(f"{a.out}/ep{d['episode']:04d}_failed_plan.json", "w")); continue
        for w in W[i].values(): w.close()
        lift = objz[i][-1] - (float(z0[i]) - float(origins[i, 2])); succ = lift > 0.05; ok_n += succ
        np.savez(f"{outd[i]}/lowdim.npz", **{k: np.array(v, np.float32) for k, v in rec[i].items()}, obj_z=np.array(objz[i]))
        task = "pick up the object"
        json.dump({"task": task, "frames": lens[i], "success": bool(succ), "object_lift_m": lift, "part": d["part"], "arm": d["arm"],
                   "dr": d, "plan": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in plans[i].items() if k not in ("approach", "lift")}},
                  open(f"{outd[i]}/episode.json", "w"), indent=1)
        print(f"EPISODE ep{d['episode']:04d} {d['arm']} {d['part']} frames={lens[i]} lift={lift:.3f} success={succ}", flush=True)
    print(f"BATCH_DONE envs={N} planned={sum(l > 0 for l in lens)} success={ok_n} gpu_mem_GB={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
    round_i += 1; draws = draw_round(round_i) if round_i < a.rounds else None
os._exit(0)
