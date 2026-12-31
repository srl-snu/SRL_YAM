# Runs on the robot computer through ssh stdin; writes no file there. READ ONLY: opens the three cameras (colour, green channel sent) and asks the
# already running robot server for its last joint reading (get_observation). It never opens CAN and never sends a command to an arm.
# Arguments: serial numbers of the top, left wrist and right wrist camera, port of the i2rt_SRL robot server.
import sys, os, time, json, struct, threading, queue, numpy as np

PORT = int(sys.argv[4])
CAM = [
    ("top", sys.argv[1], 5),
    ("w0", sys.argv[2], 2),
    ("w1", sys.argv[3], 2),
]  # (name, serial, send every n-th frame)
out = sys.stdout.buffer
q = queue.Queue(60)
W, H = 1280, 720
stop = threading.Event()


def put(kind, num, t, ta, b):
    try:
        q.put_nowait((struct.pack("<iqddi", kind, num, t, ta, len(b)), b))
    except queue.Full:
        pass  # a slow link drops data here instead of building up delay


def cam(j):
    import pyrealsense2 as rs

    n, s, ev = CAM[j]
    while not stop.is_set():
        p = rs.pipeline()
        try:
            c = rs.config()
            c.enable_device(s)
            c.enable_stream(rs.stream.color, W, H, rs.format.rgb8, 30)
            pr = p.start(c)
            k = pr.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            put(
                20 + j,
                0,
                0,
                time.time(),
                json.dumps(dict(name=n, K=[k.fx, 0, k.ppx, 0, k.fy, k.ppy, 0, 0, 1], dist=list(k.coeffs))).encode(),
            )
            i = 0
            while not stop.is_set():
                f = p.wait_for_frames(1500).get_color_frame()
                ta = time.time()
                i += 1
                if i % 90 == 0:
                    put(
                        20 + j,
                        0,
                        0,
                        ta,
                        json.dumps(
                            dict(name=n, K=[k.fx, 0, k.ppx, 0, k.fy, k.ppy, 0, 0, 1], dist=list(k.coeffs))
                        ).encode(),
                    )
                if i % ev == 0:
                    put(
                        j,
                        f.get_frame_number(),
                        f.get_timestamp() / 1000,
                        ta,
                        np.ascontiguousarray(np.asanyarray(f.get_data())[..., 1]).tobytes(),
                    )
        except Exception as e:
            put(30, j, 0, time.time(), (n + ": " + repr(e)).encode())
            time.sleep(1)
        finally:
            try:
                p.stop()
            except Exception:
                pass


def joints():
    import portal

    while not stop.is_set():
        c = None
        try:
            c = portal.Client(f"127.0.0.1:{PORT}")
            m = c.get_metadata().result(2.0)
            put(30, 9, 0, time.time(), ("robot server: " + str(m.get("mode"))).encode())
            while not stop.is_set():
                a = time.time()
                o = c.get_observation().result(1.0)
                b = time.time()
                off = time.time() - time.monotonic()
                put(
                    9,
                    0,
                    float(o.get("t", 0)) + off,
                    (a + b) / 2,
                    json.dumps(
                        {
                            k: (
                                o[k]
                                if k not in ("left", "right")
                                else {x: o[k][x] for x in ("pos", "vel", "eff") if x in o[k]}
                            )
                            for k in ("left", "right", "teleop_state", "estop", "mode")
                            if k in o
                        },
                        default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
                    ).encode(),
                )
                time.sleep(0.01)
        except Exception as e:
            put(30, 9, 0, time.time(), ("robot server not answering: " + type(e).__name__).encode())
            time.sleep(1)
        finally:
            try:
                c.close()
            except Exception:
                pass


T = [threading.Thread(target=cam, args=(j,), daemon=True) for j in range(3)]
T += [threading.Thread(target=joints, daemon=True)]
[t.start() for t in T]
try:
    while True:
        h, b = q.get()
        out.write(h)
        out.write(b)
        out.flush()
except (BrokenPipeError, KeyboardInterrupt):
    pass
stop.set()
time.sleep(0.5)

os._exit(0)
