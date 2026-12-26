"""Replay a real hitl/finetuning episode in sim with fixed (identified) gains and write a
real-vs-sim video: top row = real agentview | wrist_left | wrist_right, bottom row = sim, same frame.
Also reports the joint tracking error of the replay (sim joints vs recorded follower joints)."""
import argparse, json, math, re
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--trial", type=Path, required=True, help="LeRobot trial dir (data/, videos/)")
p.add_argument("--gains", type=str, default=None, help="JSON {stiffness:{joint:K}, damping:{joint:D}}")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--label", type=str, default="")
p.add_argument("--max_frames", type=int, default=0)
p.add_argument("--no_video", action="store_true", help="physics only: no cameras, just the tracking error")
p.add_argument("--err_npy", type=str, default=None, help="save per-frame |sim-real| joint error (T, 12) here")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.headless = True; a.enable_cameras = not a.no_video
app = AppLauncher(a).app

import os, sys, traceback
def _die(*exc):
    traceback.print_exception(*exc); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.excepthook = _die
import numpy as np, torch, pandas as pd, imageio.v2 as imageio
import cv2
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import TiledCameraCfg
import yam_real2sim as Y

df = pd.read_parquet(next((a.trial / "data").rglob("*.parquet")))
act = np.stack(df["action"].values).astype(np.float64)
state = np.stack(df["observation.state"].values).astype(np.float64)
T = len(df) if a.max_frames <= 0 else min(len(df), a.max_frames)
cols = [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13]

cfg = Y.Real2SimEnvCfg()
cfg.scene.num_envs = 1
cfg.scene.scene_cam = None
cfg.terminations.sim2ruin = None
cfg.terminations.time_out = None
cfg.events.arm_gains = None
cfg.observations.policy.concatenate_terms = False  # SimVLA step() writes obs_buf['policy']['subtask_index']
WR_POS, WR_ROT = (0.0, -0.07043, 0.07701), (0.97630, -0.21644, 0.0, 0.0)  # linear_4310 D405 mount, ROS optical
if a.no_video:
    cfg.scene.camera = None
for side in (() if a.no_video else ("left", "right")):
    setattr(cfg.scene, f"{side}_wrist", TiledCameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{side}_gripper/wrist_cam", update_period=0.0, height=480, width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(intrinsic_matrix=Y.D405_K, width=640, height=480,
                                                               focal_length=1.88, clipping_range=(0.02, 10.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=WR_POS, rot=WR_ROT, convention="ros")))
if a.gains:
    g = json.load(open(a.gains))
    for prop in ("stiffness", "damping"):
        for jn, val in g.get(prop, {}).items():
            owners = [x for x in cfg.scene.robot.actuators.values() if any(re.fullmatch(e, jn) for e in x.joint_names_expr)]
            cur = getattr(owners[0], prop)
            if not isinstance(cur, dict):
                cur = {}
            # exact-name keys only (a regex key next to an exact name double-matches)
            cur = {k: v for k, v in cur.items() if not any(ch in k for ch in "()[]|.*")}
            cur[jn] = float(val)
            setattr(owners[0], prop, cur)
init = {f"left_joint{i+1}": state[0, i] for i in range(6)} | {f"right_joint{i+1}": state[0, 21 + i] for i in range(6)}
for s, c in (("left", 6), ("right", 27)):
    init[f"{s}_joint7"] = init[f"{s}_joint8"] = float(np.clip(state[0, c], 0, 1)) * Y.GRIP_STROKE
for k, v in init.items():
    cfg.scene.robot.init_state.joint_pos[k] = float(v)

env = ManagerBasedRLEnv(cfg=cfg)
env.reset()
robot = env.scene["robot"]
jidx = robot.find_joints(Y.ARM_JOINTS, preserve_order=True)[0]

caps = {}
for k in ("agentview", "wrist_left", "wrist_right"):
    vids = sorted((a.trial / "videos" / f"observation.images.{k}").rglob("*.mp4"))
    caps[k] = cv2.VideoCapture(str(vids[0])) if vids else None  # no real video copied -> black panel
def real(k):
    if caps[k] is None:
        return np.zeros((480, 640, 3), np.uint8)
    ok, f = caps[k].read()
    return f[..., ::-1] if ok else np.zeros((480, 640, 3), np.uint8)
def simimg(name):
    return env.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
def put(img, text):
    img = np.ascontiguousarray(img); cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2); return img

GOAL = torch.tensor([0], device=env.device)
w = None if a.no_video else imageio.get_writer(str(a.out), fps=30, codec="libx264", quality=7)
errs = []
with torch.inference_mode():
    for t in range(T):
        # SimVLA fork: step(action, env_goal_indices)
        env.step(torch.tensor(act[t, cols], dtype=torch.float32, device=env.device).unsqueeze(0), GOAL)
        sq = robot.data.joint_pos[0, jidx].cpu().numpy()
        tgt = state[min(t + 1, len(df) - 1), Y.STATE_COLS]
        errs.append(np.abs(sq - tgt))
        if w is None:
            continue
        top = np.concatenate([put(real("agentview"), f"REAL agentview {a.label}"), put(real("wrist_left"), "REAL wrist_left"),
                              put(real("wrist_right"), "REAL wrist_right")], 1)
        bot = np.concatenate([put(simimg("camera"), f"SIM top D405  t={t}"), put(simimg("left_wrist"), "SIM wrist_left"),
                              put(simimg("right_wrist"), "SIM wrist_right")], 1)
        w.append_data(cv2.resize(np.concatenate([top, bot], 0), (1440, 720)))
if w is not None:
    w.close()
e = np.array(errs)
if a.err_npy:
    np.save(a.err_npy, e)
print("REPLAY_DONE", a.label, "frames", T, "mean_abs_err_rad", round(float(e.mean()), 4),
      "per_joint", np.round(e.mean(0), 4).tolist(), "max_abs_err_rad", round(float(e.max()), 4), flush=True)
import os, sys
sys.stdout.flush(); os._exit(0)  # Kit shutdown can hang for minutes; results are already written
