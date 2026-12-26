"""Chunk-relative (delta) joint actions for lerobot ACT, by patching ACTPolicy.
Training: the absolute action chunk a[t..t+49] becomes a[t+k] - q[t] for the 12 arm joints (q = joint position in
observation.state at the chunk start); grippers stay absolute. Inference: the predicted delta chunk is added back to
the current q, so the policy's output stays absolute and the rest of the stack (queue, temporal ensemble,
postprocessor) is unchanged. Activated by ACT_DELTA=<delta_stats.json>."""
import os, json, torch
from lerobot.policies.act import modeling_act as M

CFG = json.load(open(os.environ["ACT_DELTA"]))
ST = json.load(open(CFG["stats_path"]))
AJ = list(range(0, 6)) + list(range(7, 13))        # action: [L j1-6, L g, R j1-6, R g]
SJ = list(range(0, 6)) + list(range(21, 27))       # state: per arm 21 = q6, g, qd6, gd, tau6, taug
EPS = 1e-8

def _t(x, ref): return torch.tensor(x, dtype=ref.dtype, device=ref.device)

def _abs_state(sn):
    return sn * _t(ST["observation.state"]["std"], sn) + _t(ST["observation.state"]["mean"], sn)

def to_delta(an, sn):
    a = an * _t(ST["action"]["std"], an) + _t(ST["action"]["mean"], an)
    s = _abs_state(sn)
    d = a.clone(); d[..., AJ] = a[..., AJ] - s[:, None, SJ]
    return (d - _t(CFG["delta_mean"], an)) / (_t(CFG["delta_std"], an) + EPS)

def from_delta(dn, sn):
    d = dn * _t(CFG["delta_std"], dn) + _t(CFG["delta_mean"], dn)
    s = _abs_state(sn)
    a = d.clone(); a[..., AJ] = d[..., AJ] + s[:, None, SJ]
    return (a - _t(ST["action"]["mean"], dn)) / (_t(ST["action"]["std"], dn) + EPS)

_fwd, _pred = M.ACTPolicy.forward, M.ACTPolicy.predict_action_chunk

def forward(self, batch):
    batch = dict(batch); batch["action"] = to_delta(batch["action"], batch["observation.state"])
    return _fwd(self, batch)

@torch.no_grad()
def predict_action_chunk(self, batch):
    return from_delta(_pred(self, batch), batch["observation.state"])

M.ACTPolicy.forward = forward; M.ACTPolicy.predict_action_chunk = predict_action_chunk
print("ACT_DELTA patch active:", os.environ["ACT_DELTA"], flush=True)
