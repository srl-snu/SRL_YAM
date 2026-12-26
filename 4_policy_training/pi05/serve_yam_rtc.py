# pi0.5 policy server with real-time chunking (RTC, Black et al. 2025, arXiv:2506.07339) for the YAM booth.
#   python serve_yam_rtc.py CKPT_DIR PORT
# Request = the usual openpi observation dict, optionally with
#   "rtc_prev": (K, 14) absolute actions of the previous chunk that have NOT been executed yet when this observation
#               was taken (row 0 = the action for the frame of this observation), robot units, gripper 1=open
#   "rtc_d":    inference delay in frames (rows 0..d-1 of the new chunk are frozen to rtc_prev)
#   "rtc_s":    execution horizon (rows >= H-s get zero weight)
# Without "rtc_prev" the server samples exactly like serve_yam.py.
import sys, time, numpy as np, jax, jax.numpy as jnp
import yam_config  # noqa: F401  registers pi05_yam_booth
from openpi.training import config as C
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.models import pi0 as _pi0, model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils
import einops

BETA = float(__import__('os').environ.get('RTC_BETA', '5.0'))
import os
DEBUG = os.environ.get('RTC_DEBUG') == '1'
GUIDE = os.environ.get('RTC_GUIDE', 'vjp'); REPLACE = os.environ.get('RTC_REPLACE') == '1'   # vjp = paper (Pi-GDM); identity = g = weighted error (Jacobian ~ I)


def sample_actions_rtc(self, rng, observation, prev, w, num_steps=10, beta=BETA):
    """Flow sampling with Pi-GDM inpainting guidance toward `prev` (normalized model-space actions, (b, H, D)),
    weighted per row by `w` (H,) and per dim by w's broadcast (only real action dims are non-zero in prev mask)."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps                       # openpi: t=1 noise -> t=0 data
    b = observation.state.shape[0]
    noise = jax.random.normal(rng, (b, self.action_horizon, self.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def velocity(x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, jnp.broadcast_to(time, b))
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        p_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full = jnp.concatenate([p_mask, suffix_attn_mask], axis=-1)
        pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm([None, suffix_tokens], mask=full, positions=pos, kv_cache=kv_cache,
                                                 adarms_cond=[None, adarms_cond])
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    def step(carry):
        x_t, time = carry
        # predicted clean actions x0 = x_t - t * v  and its VJP (paper: A^1_hat = A^tau + (1 - tau) v, tau = 1 - t)
        def x0_of(x):
            v = velocity(x, time)
            return x - time * v, v
        x0_hat, vjp_fn, v_t = jax.vjp(x0_of, x_t, has_aux=True)
        err = (prev - x0_hat) * w
        g = vjp_fn(err)[0] if GUIDE == 'vjp' else err
        if DEBUG: jax.debug.print('t={t:.2f} |err|={e:.4f} |g|={g:.4f} c={c:.2f}', t=time, e=jnp.abs(err).sum(), g=jnp.abs(g).sum(), c=jnp.minimum(beta, (1.0 - (1.0-time)) / jnp.maximum((1.0-time) * ((time) ** 2 / ((1.0-time) ** 2 + time ** 2)), 1e-6)))
        tau = 1.0 - time
        r2 = (1.0 - tau) ** 2 / (tau ** 2 + (1.0 - tau) ** 2)
        c = jnp.minimum(beta, (1.0 - tau) / jnp.maximum(tau * r2, 1e-6))
        x_new = x_t + dt * v_t + (-dt) * c * g
        if REPLACE:   # hard inpainting of the frozen rows (w == 1): put them exactly on the noisy path of prev
            t_new = time + dt
            hard = (w >= 1.0)
            x_new = jnp.where(hard, t_new * noise + (1.0 - t_new) * prev, x_new)
        return x_new, time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


_pi0.Pi0.sample_actions_rtc = sample_actions_rtc


class RTCPolicy:
    def __init__(self, pol):
        self.p = pol
        self.rtc = nnx_utils.module_jit(pol._model.sample_actions_rtc)
        self.H, self.D = pol._model.action_horizon, pol._model.action_dim

    @property
    def metadata(self):
        return self.p.metadata

    def infer(self, obs):
        prev = obs.pop("rtc_prev", None); d = int(obs.pop("rtc_d", 0)); s = int(obs.pop("rtc_s", 25))
        if prev is None or len(prev) == 0:
            out = self.p.infer(obs); out["rtc"] = False; return out
        p = self.p; H = self.H
        prev = np.asarray(prev, np.float32)[:, :14]; K = len(prev)
        full = np.concatenate([prev, np.repeat(prev[-1:], H - K, 0)], 0) if K < H else prev[:H]
        # previous plan -> model space with the same transforms as training (gripper flip, delta to the current state,
        # normalization, padding)
        prev_n = np.asarray(p._input_transform(dict(obs, actions=full))["actions"], np.float32)
        inputs = p._input_transform(dict(obs))
        # soft mask (paper Eq. 5): 1 for i < d, exponential decay for d <= i < H - s, 0 afterwards; real dims only
        i = np.arange(H); w = np.zeros(H, np.float32)
        ci = (H - s - i) / max(H - s - d + 1, 1)
        w[i < d] = 1.0
        mid = (i >= d) & (i < min(H - s, K))
        w[mid] = ci[mid] * (np.exp(ci[mid]) - 1) / (np.e - 1)
        w[i >= K] = 0.0
        W = np.zeros((H, self.D), np.float32); W[:, :14] = w[:, None]
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        p._rng, rng = jax.random.split(p._rng)
        t0 = time.monotonic()
        acts = jax.block_until_ready(self.rtc(rng, _model.Observation.from_dict(inputs), jnp.asarray(prev_n)[None], jnp.asarray(W)[None]))
        ms = (time.monotonic() - t0) * 1000
        out = {"state": np.asarray(inputs["state"][0]), "actions": np.asarray(acts[0])}
        out = p._output_transform(out); out["policy_timing"] = {"infer_ms": ms}; out["rtc"] = True
        return out


if __name__ == "__main__":
    ck, port = sys.argv[1], int(sys.argv[2])
    pol = RTCPolicy(policy_config.create_trained_policy(C.get_config(__import__("os").environ.get("YAM_CFG","pi05_yam_booth")), ck))
    print("SERVER_READY", ck, port, flush=True)
    websocket_policy_server.WebsocketPolicyServer(pol, host="0.0.0.0", port=port).serve_forever()
