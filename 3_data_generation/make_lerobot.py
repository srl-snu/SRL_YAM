"""Recorded sim episodes (exec_record.py output dirs) -> LeRobot v3.0 dataset with the SAME features as the
real hitl/finetuning data (robot_type yam_bimanual, 30 fps, h264 videos)."""
import argparse, json, shutil
from functools import partial
from pathlib import Path
import numpy as np, imageio.v2 as imageio

import lerobot.datasets.lerobot_dataset as LD
from lerobot.datasets.video_utils import encode_video_frames

p = argparse.ArgumentParser()
p.add_argument("--episodes", nargs="+", default=None)
p.add_argument("--ep_root", default=None, help="dir of ep* folders: take the first --per_arm successes of each arm")
p.add_argument("--per_arm", type=int, default=50)
p.add_argument("--root", required=True)
p.add_argument("--repo_id", default="local/yam_sim_pick")
p.add_argument("--ref_info", default=str(Path(__file__).resolve().parent / "ref_info.json"))   # meta/info.json of a real hitl/finetuning trial (features)
a = p.parse_args()

LD.encode_video_frames = partial(encode_video_frames, vcodec="h264")   # match the real data (h264, yuv420p)
ref = json.load(open(a.ref_info))
DEFAULT = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
features = {k: v for k, v in ref["features"].items() if k not in DEFAULT}
for v in features.values():
    v["shape"] = tuple(v["shape"])
    if v["dtype"] == "video":
        v.pop("info", None)
if Path(a.root).exists():
    shutil.rmtree(a.root)
import re as _re
if a.ep_root:
    sel = {"left": [], "right": []}
    for ep in sorted(Path(a.ep_root).glob("ep[0-9]*")):
        if not (ep / "episode.json").exists(): continue
        m = json.load(open(ep / "episode.json"))
        if m["success"] and len(sel[m["arm"]]) < a.per_arm: sel[m["arm"]].append(ep)
    print("selected", {k: len(v) for k, v in sel.items()})
    # interleave left / right
    a.episodes = [e for pair in zip(sel["left"], sel["right"]) for e in pair]
def task_of(meta):
    kind = _re.sub(r"[0-9_]+$|_[lr]$", "", meta.get("part", "object").split("__")[-1]).replace("_", " ")
    return f"pick up the {kind} with the {meta['arm']} arm" if "arm" in meta else meta["task"]
ds = LD.LeRobotDataset.create(repo_id=a.repo_id, fps=30, root=a.root, robot_type="yam_bimanual", features=features,
                              use_videos=True, image_writer_threads=4)
for ep in a.episodes:
    ep = Path(ep); meta = json.load(open(ep / "episode.json")); low = np.load(ep / "lowdim.npz")
    vids = {k: imageio.get_reader(str(ep / f"{k}.mp4")) for k in ("agentview", "wrist_left", "wrist_right")}
    frames = {k: [f for f in r] for k, r in vids.items()}
    T = meta["frames"]
    for t in range(T):
        fr = {k: low[k][t].astype(np.float32) for k in ("observation.state", "observation.eef", "observation.leader",
                                                         "observation.control_mode", "action")}
        fr["next.done"] = np.array([t == T - 1]); fr["next.success"] = np.array([bool(meta["success"]) and t == T - 1])
        for k in frames:
            fr[f"observation.images.{k}"] = frames[k][t]
        fr["task"] = task_of(meta)
        ds.add_frame(fr)
    ds.save_episode()
    print("saved episode", ep, T, "frames, success", meta["success"])
ds.finalize()
with open(Path(a.root) / "meta" / "dr_draws.jsonl", "w") as f:
    for k, ep in enumerate(a.episodes):
        m = json.load(open(Path(ep) / "episode.json"))
        f.write(json.dumps({"episode_index": k, "source": str(ep), "task": task_of(m), "part": m.get("part"), "arm": m.get("arm"),
                            "object_lift_m": m.get("object_lift_m"), "dr": m.get("dr"), "plan": m.get("plan")}) + "\n")
print("DATASET", a.root)
