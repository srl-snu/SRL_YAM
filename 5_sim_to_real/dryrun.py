"""Policy dry run (never sends commands to the robot).
Reads the real robot state (read-only) and the NUC camera streams, builds the observation exactly like the i2rt_SRL bridge, queries the
policy server, records the action chunks, checks for danger signs and draws the first chunk onto the top-camera image.
Every RobotClient method except get_observation is blocked.

usage (robot workstation):
  bash 5_sim_to_real/run_dryrun.sh left [--n 20] [--period 1.0]
  output: $YAM_SERVE_DIR/dryrun/<time>_<arm>/ (default ~/yam_serve/dryrun/)  (queries.npz, plot_*.png, frames_*.jpg, report.txt)
"""
import argparse, os, sys, time, json, datetime
import numpy as np
I2RT_DIR = os.path.expanduser(os.environ.get("I2RT_DIR", "~/i2rt_SRL")); YAM_SERVE_DIR = os.path.expanduser(os.environ.get("YAM_SERVE_DIR", "~/yam_serve"))
sys.path[:0] = [I2RT_DIR, os.path.join(I2RT_DIR, "policy_serving")]
from workstation.lerobot_recorder.deploy_main import build_configs
from workstation.policy_bridge.deploy_runner import DeploymentPolicyRunner as DR
from i2rt.serving.robot_client import RobotClient
from yam_policy import WebsocketClientPolicy

ap = argparse.ArgumentParser()
ap.add_argument("arm", choices=["left", "right"]); ap.add_argument("--n", type=int, default=20)
ap.add_argument("--period", type=float, default=1.0); ap.add_argument("--no-camera", action="store_true")
ap.add_argument("--fake-images", action="store_true", help="grey images instead of cameras (connection test)")
a = ap.parse_args()
prompt = f"pick up the leg with the {a.arm} arm"
rec_cfg, br_cfg, _ = build_configs(["--prompt", prompt, "--task", prompt] + (["--robot-host", "127.0.0.1", "--robot-port", os.environ["DRYRUN_ROBOT_PORT"]] if os.environ.get("DRYRUN_ROBOT_PORT") else []))

# ---- robot: read-only. Command methods raise immediately. ----
if os.environ.get("DRYRUN_ROBOT_PORT"): br_cfg.robot_host = "127.0.0.1"   # local sim robot server for testing
robot = RobotClient(host=br_cfg.robot_host, port=br_cfg.robot_port, timeout=3.0)
def _blocked(*_a, **_k): raise RuntimeError("dryrun: robot commands are disabled")
for name in ("set_policy_action", "command", "set_intervention", "set_policy_running", "set_leader_mirror",
             "finish_dagger_run", "set_sim_engage", "set_estop"):
    if hasattr(robot, name): setattr(robot, name, _blocked)
print("robot metadata:", {k: v for k, v in robot.metadata.items() if not isinstance(v, (list, dict)) or len(str(v)) < 200})

cams = None
if not a.fake_images:
    from workstation.lerobot_recorder.remote_cameras import RemoteCameraManager
    cams = RemoteCameraManager(rec_cfg); cams.start()
    for _ in range(50):
        if cams.healthy: break
        time.sleep(0.2)
    print("cameras healthy:", cams.healthy)

pol = WebsocketClientPolicy(br_cfg.policy_host, br_cfg.policy_port); meta = pol.get_server_metadata()
print("policy metadata:", meta)
shim = type("S", (), {})(); shim._image_shape = tuple(meta["image_shape"]); shim.cfg = type("C", (), {})()
shim.cfg.image_keys = meta["image_keys"]; shim.cfg.prompt = prompt; shim._fuse = DR._fuse; shim._fit = DR._fit


# ---- draw the action chunk on the top-camera image: joints -> FK(grasp_site, arm base) -> NUC calibration base_T_agentview -> pinhole ----
import yaml, mujoco
from PIL import ImageDraw
from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
from i2rt.robots.kinematics import Kinematics
_xml = combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310); _nq = mujoco.MjModel.from_xml_path(_xml).nq
_kin = Kinematics(_xml, "grasp_site")
_ext = {}
try:
    _rig = yaml.safe_load(open(os.environ.get("NUC_CONFIG", os.path.join(YAM_SERVE_DIR, "nuc_config.yaml"))))
    for _s in ("left", "right"):
        _ext[_s] = np.array(_rig["cameras"]["agentview"]["extrinsic"][_s]["matrix"], float)   # base_T_cam (per arm)
except Exception as _e: print("no agentview extrinsic:", _e)
def _fk(q6): return _kin.fk(np.r_[np.asarray(q6, float)[:6], np.zeros(_nq - 6)])[:3, 3]
def _proj(side, pts, K):
    T = np.linalg.inv(_ext[side]); P = (T[:3, :3] @ np.asarray(pts).T).T + T[:3, 3]
    z = np.maximum(P[:, 2], 1e-3); return np.c_[K["fx"] * P[:, 0] / z + K["cx"], K["fy"] * P[:, 1] / z + K["cy"]], P[:, 2] > 0
def overlay(img, pos, act, arm, K):
    """img 640x480 agentview. Current gripper tip (white circle) and the tip path of the 50-frame chunk (green -> red, 1.67 s)."""
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im)
    if not _ext: d.text((10, 10), "no extrinsic", fill=(255, 0, 0)); return im
    for side, o in (("left", 0), ("right", 7)):
        cur = _fk(pos[o:o+6]); (uv,), ok = _proj(side, [cur], K)
        path = np.stack([_fk(act[t, o:o+6]) for t in range(len(act))]); puv, pok = _proj(side, path, K)
        if side == arm or np.linalg.norm(path - cur, axis=1).max() > 0.01:
            for t in range(len(act) - 1):
                c = (int(255 * t / 49), int(255 * (1 - t / 49)), 0)
                d.line([tuple(puv[t]), tuple(puv[t + 1])], fill=c, width=3)
            for t in range(0, len(act), 10):
                g = act[t, o + 6]; r = 4 if g > 0.5 else 7; c = (0, 200, 255) if g > 0.5 else (255, 0, 255)
                d.ellipse([puv[t][0]-r, puv[t][1]-r, puv[t][0]+r, puv[t][1]+r], outline=c, width=2)
        d.ellipse([uv[0]-8, uv[1]-8, uv[0]+8, uv[1]+8], outline=(0, 0, 0), width=4); d.ellipse([uv[0]-6, uv[1]-6, uv[0]+6, uv[1]+6], outline=(255, 255, 255), width=2)
        mv = np.linalg.norm(path[-1] - cur) * 100
        d.text((uv[0] + 10, uv[1] - 10), f"{side} now  (moves {mv:.0f} cm)", fill=(255, 255, 255))
    d.text((8, 8), "white=current gripper  line: green(0s)->red(1.67s)  circles every 10 steps: cyan=open, magenta=closed", fill=(255, 255, 0))
    return im
_K_FALLBACK = {"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0}
out = os.path.join(YAM_SERVE_DIR, f"dryrun/{datetime.datetime.now():%m%d_%H%M%S}_{a.arm}"); os.makedirs(out)
A = 0 if a.arm == "left" else 7; JL = np.array([[-2.6, 2.6], [0, 3.6], [0, 3.6], [-1.6, 1.6], [-1.6, 1.6], [-2.1, 2.1]])  # rough joint limits (warnings only)
recs = []; warn_all = []
from PIL import Image
for q in range(a.n):
    t0 = time.time()
    ro = robot.get_observation()
    imgs = cams.read() if cams else {k: np.full((480, 640, 3), 128, np.uint8) for k in ("agentview", "wrist_left", "wrist_right")}
    obs = DR._build_obs(shim, ro, imgs)
    if not obs: print("observation incomplete (arm state missing)", {k: (list(v) if isinstance(v, dict) else v) for k, v in ro.items() if k in ("left", "right")}); time.sleep(a.period); continue
    ti = time.time(); act = np.asarray(pol.infer(obs)["actions"]); dt = time.time() - ti
    st = obs["observation/state"]; pos = np.r_[st[0:7], st[21:28]]
    w = []
    d0 = np.abs(act[0] - pos)[[0,1,2,3,4,5,7,8,9,10,11,12]]
    if d0.max() > 0.15: w.append(f"first action jumps {d0.max():.2f} rad from current pose")
    v = np.abs(np.diff(act[:, :], axis=0))[:, [0,1,2,3,4,5,7,8,9,10,11,12]].max() * 30
    if v > 3.0: w.append(f"max implied joint speed {v:.1f} rad/s")
    for s, o in (("left", 0), ("right", 7)):
        lo = (act[:, o:o+6] < JL[:, 0] - 0.05).any(0); hi = (act[:, o:o+6] > JL[:, 1] + 0.05).any(0)
        if lo.any() or hi.any(): w.append(f"{s} joints {np.flatnonzero(lo|hi).tolist()} outside rough limits")
    idle = 7 - A
    if np.abs(act[:, idle:idle+6] - pos[idle:idle+6]).max() > 0.1: w.append("idle arm moves > 0.1 rad")
    recs.append(dict(t=t0, state=st, pos=pos, act=act, infer_s=dt))
    K = (cams.intrinsics("agentview") if cams else None) or _K_FALLBACK
    try: overlay(imgs["agentview"], pos, act, a.arm, K).save(f"{out}/overlay_{q:03d}.jpg", quality=92)
    except Exception as _e: print("overlay failed:", _e)
    if q < 3 or q % 5 == 0:
        Image.fromarray(np.concatenate([obs[k] for k in meta["image_keys"].values()], 1)).save(f"{out}/frames_{q:03d}.jpg")
    np.set_printoptions(precision=3, suppress=True)
    print(f"[{q}] infer {dt*1e3:.0f} ms | {a.arm} pos {pos[A:A+7]} | a[0] {act[0, A:A+7]} | a[49] {act[49, A:A+7]} | idle-grip cmd {act[0, 13-A if A==0 else 6]:.2f}"
          + ("  WARN: " + "; ".join(w) if w else ""), flush=True)
    warn_all += [f"[{q}] {x}" for x in w]
    time.sleep(max(0, a.period - (time.time() - t0)))

if recs:
    np.savez(f"{out}/queries.npz", **{k: np.stack([r[k] for r in recs]) for k in ("t", "state", "pos", "act", "infer_s")})
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = [f"{a.arm[0].upper()}j{i+1}" for i in range(6)] + [f"{a.arm[0].upper()}grip"]
    for qi in sorted({0, len(recs)//2, len(recs)-1}):
        r = recs[qi]; f, ax = plt.subplots(2, 4, figsize=(14, 6)); ax = ax.ravel()
        for j in range(7):
            ax[j].plot(np.arange(50)/30, r["act"][:, A+j], label="policy chunk"); ax[j].axhline(r["pos"][A+j], color="k", ls="--", label="current")
            ax[j].set_title(names[j]); ax[j].set_xlabel("s")
        ax[7].plot(np.arange(50)/30, r["act"][:, 7-A:7-A+6] - r["pos"][7-A:7-A+6]); ax[7].set_title("idle arm: chunk - current")
        ax[0].legend(fontsize=7); f.suptitle(f"query {qi}  infer {r['infer_s']*1e3:.0f} ms"); f.tight_layout(); f.savefig(f"{out}/plot_{qi:03d}.png", dpi=80); plt.close(f)
open(f"{out}/report.txt", "w").write(f"queries {len(recs)} prompt {prompt}\nwarnings {len(warn_all)}\n" + "\n".join(warn_all) + "\n")
print("DONE", out, "warnings", len(warn_all))
if cams and hasattr(cams, "stop"): cams.stop()
