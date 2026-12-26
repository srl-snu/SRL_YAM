"""Physics-only batch evaluation: one Isaac process, one env per (gains, delay) config, every trial
replayed in turn. Saves per-frame |sim - real| joint errors to <out>/<config>__<trial>.npy and
prints a table. Configs: --cfg name=gains.json:delay (repeatable)."""
import argparse, json, os, re
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--cfg", action="append", required=True, help="name=gains.json:delay")
p.add_argument("--trial", action="append", required=True, help="label=trial_dir")
p.add_argument("--out", type=Path, default=Path("eval"))
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.headless = True
os.environ.setdefault("YAM_ACTION_DELAY_MAX", "4"); os.environ.pop("YAM_ACTION_DELAY", None)
app = AppLauncher(a).app

import sys, traceback
sys.excepthook = lambda *e: (traceback.print_exception(*e), sys.stdout.flush(), os._exit(1))
import numpy as np, torch, pandas as pd
import isaaclab.simvla as simvla
from isaaclab.envs import ManagerBasedRLEnv
import yam_real2sim as Y

cfgs = []
for c in a.cfg:
    name, rest = c.split("=", 1); gpath, dl = rest.rsplit(":", 1)
    cfgs.append((name, json.load(open(gpath)) if gpath != "default" else None, int(dl)))
N = len(cfgs); a.out.mkdir(parents=True, exist_ok=True)

ec = Y.Real2SimEnvCfg()
ec.scene.num_envs = N; ec.scene.camera = None; ec.scene.scene_cam = None
ec.terminations.sim2ruin = None; ec.terminations.time_out = None; ec.events.arm_gains = None
ec.observations.policy.concatenate_terms = False
env = ManagerBasedRLEnv(cfg=ec); env.reset()
robot = env.scene["robot"]; dev = env.device
jall = robot.joint_names
K = robot.data.joint_stiffness.clone(); D = robot.data.joint_damping.clone()
for i, (_, g, _) in enumerate(cfgs):
    if g is None:
        continue
    for jn, v in g["stiffness"].items(): K[i, jall.index(jn)] = v
    for jn, v in g["damping"].items(): D[i, jall.index(jn)] = v
for act in robot.actuators.values():  # keep the actuator objects consistent with what PhysX gets
    ids = act.joint_indices if isinstance(act.joint_indices, torch.Tensor) else torch.arange(len(jall), device=dev)
    act.stiffness[:] = K[:, ids]; act.damping[:] = D[:, ids]
robot.write_joint_stiffness_to_sim(K); robot.write_joint_damping_to_sim(D)
jidx = robot.find_joints(Y.ARM_JOINTS, preserve_order=True)[0]
cols = [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13]
GOAL = torch.zeros(N, dtype=torch.long, device=dev)
rows = []
with torch.inference_mode():
    for tr in a.trial:
        lab, tdir = tr.split("=", 1)
        df = pd.read_parquet(next((Path(tdir) / "data").rglob("*.parquet")))
        act_ = np.stack(df["action"].values); st = np.stack(df["observation.state"].values)
        q0 = robot.data.default_joint_pos.clone()
        for k, c in enumerate(Y.STATE_COLS): q0[:, jidx[k]] = float(st[0, c])
        for s, c in (("left", 6), ("right", 27)):
            for j in (7, 8): q0[:, jall.index(f"{s}_joint{j}")] = float(np.clip(st[0, c], 0, 1)) * Y.GRIP_STROKE
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        env.action_manager.reset()  # clear the delay history
        simvla.yam_delay = torch.tensor([c[2] for c in cfgs], device=dev)
        errs = []
        for t in range(len(df)):
            env.step(torch.tensor(act_[t, cols], dtype=torch.float32, device=dev).unsqueeze(0).repeat(N, 1), GOAL)
            simvla.yam_delay = torch.tensor([c[2] for c in cfgs], device=dev)
            sq = robot.data.joint_pos[:, jidx].cpu().numpy()
            errs.append(np.abs(sq - st[min(t + 1, len(df) - 1), Y.STATE_COLS][None]))
        e = np.stack(errs, 1)  # (N, T, 12)
        for i, (name, _, dl) in enumerate(cfgs):
            np.save(a.out / f"{name}__{lab}.npy", e[i])
            rmse = float(np.degrees(np.sqrt((e[i] ** 2).mean())))
            rows.append((lab, name, dl, rmse, float(np.degrees(e[i].mean())), float(np.degrees(e[i].max()))))
            print(f"EVAL {lab:14s} {name:18s} delay={dl} rmse={rmse:.3f}deg mean={np.degrees(e[i].mean()):.3f}deg max={np.degrees(e[i].max()):.2f}deg", flush=True)
json.dump(rows, open(a.out / "eval_rows.json", "w"), indent=1)
print("EVAL_DONE", flush=True); os._exit(0)
