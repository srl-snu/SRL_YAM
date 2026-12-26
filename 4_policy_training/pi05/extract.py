# mp4 -> packed 320x240 JPEG frames (the OPENPI_FRAME_CACHE format of the patched openpi data_loader). EX_V=videos dir, EX_O=output, EX_NP=processes
import av, io, sys, numpy as np
from pathlib import Path
from multiprocessing import Pool
import os
V=Path(os.environ.get("EX_V",os.path.join(os.environ.get("LEROBOT_ROOT","lerobot"),"yam_sim_pick_booth032_1000/videos"))); O=Path(os.environ.get("EX_O",os.path.join(os.environ.get("PI05_WORK","."),"frame_cache032")))
def one(p):
    rel=p.relative_to(V); b=O/rel.parent; b.mkdir(parents=True,exist_ok=True); s=rel.stem
    if (b/f"{s}.offsets.npy").exists(): return str(rel),"skip"
    ts=[];off=[0]
    with av.open(str(p)) as c, open(b/f"{s}.frames.bin","wb") as f:
        st=c.streams.video[0]; st.thread_type="AUTO"; st.codec_context.thread_count=4
        for fr in c.decode(st):
            q=io.BytesIO(); fr.to_image(width=320,height=240,interpolation="AREA").save(q,"JPEG",quality=95,subsampling=0)
            off.append(off[-1]+f.write(q.getvalue())); ts.append(float(fr.pts*st.time_base))
    np.save(b/f"{s}.timestamps.npy",np.array(ts)); np.save(b/f"{s}.offsets.npy",np.array(off,dtype=np.int64))
    return str(rel),len(ts),off[-1]/1e9
if __name__=="__main__":
    fs=sorted(V.rglob("*.mp4"))
    with Pool(int(os.environ.get("EX_NP","7"))) as P:
        for r in P.imap_unordered(one,fs): print(r,flush=True)
    print("EXTRACT_DONE",flush=True)
