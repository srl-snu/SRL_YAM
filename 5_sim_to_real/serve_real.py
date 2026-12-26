"""pi0.5 YAM booth policy server for the real robot (same openpi websocket protocol as the i2rt_SRL policy_bridge).
usage: python serve_real.py CKPT_DIR [--port 8000] [--arm left|right] [--cfg pi05_yam_booth]
- image keys and size are announced in the handshake metadata (training data: 320x240 frame cache -> the model pads/resizes to 224).
- only two prompts were seen in training; any other prompt from the client is replaced by the training prompt for --arm."""
import argparse, os, sys, time, logging
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, yam_config  # noqa: F401  registers pi05_yam_booth
from openpi.training import config as C
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--arm", choices=["left", "right"], default="left"); ap.add_argument("--cfg", default="pi05_yam_booth")
a = ap.parse_args()
PROMPTS = {"left": "pick up the leg with the left arm", "right": "pick up the leg with the right arm"}
IMAGE_KEYS = {"agentview": "observation/images/agentview", "wrist_left": "observation/images/wrist_left", "wrist_right": "observation/images/wrist_right"}

class Wrap:
    def __init__(self, pol): self.pol = pol; self.n = 0
    @property
    def metadata(self): return getattr(self.pol, "metadata", {})
    def infer(self, obs):
        obs = dict(obs)
        p = obs.get("prompt")
        if p not in PROMPTS.values(): obs["prompt"] = PROMPTS[a.arm]
        miss = [k for k in IMAGE_KEYS.values() if k not in obs]
        if miss: raise KeyError(f"missing images {miss}; got {sorted(obs)}")
        st = np.asarray(obs["observation/state"]);
        if st.shape[-1] != 42: raise ValueError(f"state must be 42 (pos,vel,eff x 7 x 2 arms), got {st.shape}")
        t = time.time(); out = self.pol.infer(obs); dt = time.time() - t
        self.n += 1
        if self.n <= 3 or self.n % 50 == 0:
            print("infer #%d %.0f ms prompt=%r state_pos=%s act0=%s" % (self.n, dt * 1e3, obs["prompt"],
                         np.round(st[np.r_[0:7, 21:28]], 3).tolist(), np.round(out["actions"][0], 3).tolist()), flush=True)
        return out
    def reset(self):
        if hasattr(self.pol, "reset"): self.pol.reset()

pol = policy_config.create_trained_policy(C.get_config(a.cfg), a.ckpt)
meta = {"image_keys": IMAGE_KEYS, "image_shape": [240, 320], "action_horizon": 50, "action_dim": 14,
        "prompt_default": PROMPTS[a.arm], "policy": "pi05_yam_booth"}
print("SERVER_READY", a.ckpt, a.port, meta, flush=True)
websocket_policy_server.WebsocketPolicyServer(Wrap(pol), host="0.0.0.0", port=a.port, metadata=meta).serve_forever()
