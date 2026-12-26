"""Per-dim mean/std of chunk-relative actions a[t+k] - q[t] (k < chunk, clamped at episode end) over a LeRobot dataset."""
import sys, json, glob, numpy as np, pandas as pd
root, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50
AJ = list(range(0, 6)) + list(range(7, 13)); SJ = list(range(0, 6)) + list(range(21, 27))
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
acc = []
for ep, g in df.groupby("episode_index"):
    A = np.stack(g["action"].values); S = np.stack(g["observation.state"].values); T = len(A)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(K)[None], T - 1)        # (T, K)
    D = A[idx].copy(); D[..., AJ] -= S[:, None, SJ]
    acc.append(D.reshape(-1, A.shape[1]))
D = np.concatenate(acc)
st = json.load(open(f"{root}/meta/stats.json"))
json.dump({"stats_path": f"{root}/meta/stats.json", "chunk": K, "delta_mean": D.mean(0).tolist(), "delta_std": D.std(0).tolist()}, open(out, "w"), indent=1)
print("delta std (deg, arm joints):", np.degrees(D.std(0)[AJ]).round(1)); print("abs action std (deg):", np.degrees(np.array(st["action"]["std"])[AJ]).round(1))
