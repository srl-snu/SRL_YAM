"""Build the training-frame index without the first idle segment, and the matching norm stats. The dataset itself is not modified.
Per episode, frames are kept from the frame just before the active arm's action first changes (the last idle frame)."""
import numpy as np, pyarrow.parquet as pq, pathlib, json, yam_config as Y
from openpi.shared import normalize as N
t=pq.read_table(sorted(pathlib.Path(Y.DATA,"data").rglob("*.parquet")),columns=["observation.state","action","episode_index","index","frame_index"])
f=lambda k:np.stack(t[k].to_pylist()).astype(np.float32)
assert (np.array(t["index"])==np.arange(len(t))).all()
Araw=f("action"); S=Y.flip(f("observation.state")[:,Y.SI]);A=Y.flip(Araw);E=np.array(t["episode_index"]);F=np.array(t["frame_index"]);n=len(E)
arm={}
for l in open(pathlib.Path(Y.DATA,"meta/dr_draws.jsonl")): m=json.loads(l); arm[m["episode_index"]]=0 if m["arm"]=="left" else 7
keep=np.zeros(n,bool); cut=[]
for e in np.unique(E):
    ix=np.flatnonzero(E==e); o=arm[int(e)]; a=Araw[ix,o:o+6]
    mv=np.flatnonzero(np.abs(a-a[0]).max(-1)>1e-5); on=int(mv[0]) if len(mv) else 0
    s0=max(0,on-1); keep[ix[s0:]]=True; cut.append(s0)
K=np.flatnonzero(keep); np.save(pathlib.Path(Y.ROOT,"assets/keep_trim.npy"),K)
print("frames",n,"kept",len(K),"cut per episode: min/median/max",min(cut),int(np.median(cut)),max(cut))
last=np.r_[np.flatnonzero(np.diff(E)),n-1];end=last[np.searchsorted(last,np.arange(n))];M=np.array(Y.MASK,bool);H=Y.CFG.model.action_horizon;B=Y.CFG.batch_size
def chunk(i): return A[np.minimum(i[:,None]+np.arange(H),end[i][:,None])]-(S[i]*M)[:,None]
stats={k:N.RunningStats() for k in("state","actions")}
for b in range(len(K)//B):
    i=K[b*B:(b+1)*B]; stats["state"].update(S[i]); stats["actions"].update(chunk(i))
r={k:v.get_statistics() for k,v in stats.items()}; N.save(pathlib.Path(Y.ROOT,"assets/yam_booth1000_trim"),r)
if pathlib.Path(Y.ROOT,"assets/yam_booth1000/norm_stats.json").exists():   # optional comparison with the untrimmed stats (norm.py)
    o=N.load(pathlib.Path(Y.ROOT,"assets/yam_booth1000"))
    np.set_printoptions(precision=3,suppress=True,linewidth=200)
    for k in r: print(k,"q01 old",o[k].q01[:7],"\n      new",r[k].q01[:7],"\n  q99 old",o[k].q99[:7],"\n      new",r[k].q99[:7])
print("TRIM_DONE")
