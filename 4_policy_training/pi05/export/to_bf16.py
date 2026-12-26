"""bf16 copy for inference: openpi inference loads all weights as bf16 anyway (policy_config.py:57). The original is untouched.
usage: python to_bf16.py SRC_PARAMS_DIR DST_DIR"""
import sys, pathlib, numpy as np, jax, jax.numpy as jnp, orbax.checkpoint as ocp
from openpi.models import model as M
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
p = M.restore_params(src, restore_type=np.ndarray, dtype=jnp.bfloat16)
n = sum(x.size for x in jax.tree.leaves(p)); print("params", n, "dtypes", {str(x.dtype) for x in jax.tree.leaves(p)})
with ocp.PyTreeCheckpointer() as c: c.save(dst.resolve(), {"params": p})
q = M.restore_params(dst, restore_type=np.ndarray)
d = max(float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max()) for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(q)))
print("roundtrip max diff", d, "BF16_DONE")
