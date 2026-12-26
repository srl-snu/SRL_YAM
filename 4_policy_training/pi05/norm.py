"""Same procedure as openpi scripts/compute_norm_stats.py (no shuffle, batch_size chunks, last partial batch dropped, state/actions after the
training transforms incl. deltas, official RunningStats) but without decoding videos. At the end it checks the result against the real data loader.
Writes assets/yam_booth1000 for config pi05_yam_booth (for the trim config use make_trim.py)."""
import numpy as np, pyarrow.parquet as pq, pathlib, yam_config as Y
from openpi.shared import normalize as N
t=pq.read_table(sorted(pathlib.Path(Y.DATA,"data").rglob("*.parquet")),columns=["observation.state","action","episode_index","index"])
f=lambda k:np.stack(t[k].to_pylist()).astype(np.float32)
assert (np.array(t["index"])==np.arange(len(t))).all()
S=Y.flip(f("observation.state")[:,Y.SI]);A=Y.flip(f("action"));E=np.array(t["episode_index"]);n=len(E)
last=np.r_[np.flatnonzero(np.diff(E)),n-1];end=last[np.searchsorted(last,np.arange(n))];M=np.array(Y.MASK,bool);H=Y.CFG.model.action_horizon;B=Y.CFG.batch_size
def chunk(i): return A[np.minimum(i[:,None]+np.arange(H),end[i][:,None])]-(S[i]*M)[:,None]
stats={k:N.RunningStats() for k in("state","actions")}
for b in range(n//B):
    i=np.arange(b*B,(b+1)*B); stats["state"].update(S[i]); stats["actions"].update(chunk(i))
r={k:v.get_statistics() for k,v in stats.items()}; N.save(pathlib.Path(Y.ROOT,"assets/yam_booth1000"),r)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
print("frames",n,"episodes",len(last),"batches",n//B)
for k,v in r.items(): print(k,"\n mean",v.mean,"\n std ",v.std,"\n q01 ",v.q01,"\n q99 ",v.q99)
from openpi.training import data_loader as L
dc=Y.CFG.data.create(Y.CFG.assets_dirs,Y.CFG.model); ds=L.TransformedDataset(L.create_torch_dataset(dc,H,Y.CFG.model),[*dc.repack_transforms.inputs,*dc.data_transforms.inputs])
for i in (0,int(last[0])-3,n//2,n-1):
    x=ds[i]; print(i,"diff state",np.abs(np.asarray(x["state"])-S[i]).max(),"actions",np.abs(np.asarray(x["actions"])-chunk(np.array([i]))[0]).max(),x["prompt"],{k:v.shape for k,v in x["image"].items()})
print("NORM_DONE")
