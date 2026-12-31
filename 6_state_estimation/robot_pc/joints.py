# Runs on the robot computer through ssh; writes no file there. READ ONLY: asks the running robot server for its last joint reading over ONE connection; never sends a command.
# Any error or the end of the ssh connection ends this program at once (os._exit), so nothing is ever left behind and nothing reconnects.
import sys, os, time, json, struct, threading, subprocess

PORT = int(sys.argv[1])  # of the i2rt_SRL robot server
out = sys.stdout.buffer
sys.stdout = sys.stderr


def eof():
    while sys.stdin.buffer.read(1):
        pass
    os._exit(0)


threading.Thread(target=eof, daemon=True).start()


def end(m):
    print("JOINTS END:", m, file=sys.stderr, flush=True)
    os._exit(3)


LAST = [time.time() + 4]


def dog():
    while time.time() - LAST[0] < 1.5:
        time.sleep(0.1)
    end('no answer for 1.5 s')


threading.Thread(target=dog, daemon=True).start()


def put(k, t, ta, b):
    out.write(struct.pack("<iqddi", k, 0, t, ta, len(b)) + b)
    out.flush()
    LAST[0] = time.time()


if f":{PORT} " not in subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout:
    end("robot server is not running")
try:
    import portal

    c = portal.Client(f"127.0.0.1:{PORT}")
    m = c.get_metadata().result(3.0)
    put(30, 0, time.time(), ("robot server: " + str(m.get("mode"))).encode())
    while True:
        a = time.time()
        o = c.get_observation().result(1.0)
        b = time.time()
        off = time.time() - time.monotonic()
        put(
            9,
            float(o.get("t", 0)) + off,
            (a + b) / 2,
            json.dumps(
                {
                    k: (
                        o[k] if k not in ("left", "right") else {x: o[k][x] for x in ("pos", "vel", "eff") if x in o[k]}
                    )
                    for k in ("left", "right", "teleop_state", "estop", "mode")
                    if k in o
                },
                default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
            ).encode(),
        )
        time.sleep(max(0, 0.01 - (time.time() - a)))
except BaseException as e:
    end(type(e).__name__ + " " + str(e)[:200])
