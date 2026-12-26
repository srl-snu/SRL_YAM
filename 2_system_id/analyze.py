"""Turn sysid candidate jsons into gains.

Per task and per arm joint: rank the candidates by that joint's tracking MSE over the
UNSATURATED steps (qpos_mse_joint_unsat; saturated steps carry no gain information), take the
best 5 %, and use the median stiffness / damping of that set. Final gains = median over tasks
(left and right arm kept separate). Writes gains_<task>.json, gains_final.json, summary.json.
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path("out")
PRE = sys.argv[1] if len(sys.argv) > 1 else ""   # e.g. "d2_" for the action-delay runs
TASKS = ["aux_insertion_newproc", "drawer_opened", "pickandplace_distractor_leftcuprightblock"]
per_task, summary = {}, {}
for t in TASKS:
    f = OUT / f"{PRE}sysid_{t}.json"
    if not f.exists():
        print("missing", f); continue
    d = json.load(open(f))
    names = d["joint_names"]; fit = d["fit_joints"]
    K = np.array(d["stiffness"]); D = np.array(d["damping"])
    mse_j = np.array(d.get("qpos_mse_joint_unsat") or d["qpos_mse_joint"])
    n = len(K); k = max(5, int(0.05 * n))
    g = {"stiffness": {}, "damping": {}}; rows = {}
    for jf, jn in enumerate(fit):
        ci = names.index(jn)
        top = np.argsort(mse_j[:, jf])[:k]
        g["stiffness"][jn] = float(np.median(K[top, ci])); g["damping"][jn] = float(np.median(D[top, ci]))
        rows[jn] = {"K": round(g["stiffness"][jn], 2), "D": round(g["damping"][jn], 3),
                    "rmse_deg_best": round(float(np.degrees(np.sqrt(mse_j[top[0], jf]))), 3),
                    "K_iqr_top": [round(float(x), 1) for x in np.percentile(K[top, ci], [25, 75])]}
    best = int(np.argmin(np.array(d["qpos_mse"])))
    summary[t] = {"n_candidates": n, "top_k": k, "best_env_rmse_deg": round(float(np.degrees(np.sqrt(d["qpos_mse"][best]))), 3),
                  "joints": rows}
    per_task[t] = g
    json.dump(g, open(OUT / f"{PRE}gains_{t}.json", "w"), indent=1)
final = {"stiffness": {}, "damping": {}}
for prop in final:
    for jn in next(iter(per_task.values()))[prop]:
        final[prop][jn] = float(np.median([per_task[t][prop][jn] for t in per_task]))
json.dump(final, open(OUT / f"{PRE}gains_final.json", "w"), indent=1)
json.dump(summary, open(OUT / f"{PRE}summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1)); print("FINAL", json.dumps(final))
