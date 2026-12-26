# pi0.5 policy server for the Isaac booth eval: python serve_yam.py CKPT_DIR PORT
import sys, yam_config  # noqa: F401  registers pi05_yam_booth
from openpi.training import config as C
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
ck, port = sys.argv[1], int(sys.argv[2])
pol = policy_config.create_trained_policy(C.get_config(__import__("os").environ.get("YAM_CFG","pi05_yam_booth")), ck)
print("SERVER_READY", ck, port, flush=True)
websocket_policy_server.WebsocketPolicyServer(pol, host="0.0.0.0", port=port).serve_forever()
