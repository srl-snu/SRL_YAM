# Runs on the robot computer through ssh, writes no file there. All three cameras to stdout: 8192 bytes JSON header, then per picture
# 48 bytes (camera, colour and depth frame number, colour and depth time in ms, send time), colour (rgb8), depth (z16, on the colour picture).
# When the line is slower than the cameras the oldest waiting pictures are dropped.
# Ends when stdin closes. Arguments: serial numbers of the top, left wrist and right wrist camera.
import sys, time, json, struct, threading, collections, os, numpy as np, pyrealsense2 as rs

C = [("top", sys.argv[1], 1280, 720), ("w0", sys.argv[2], 640, 360), ("w1", sys.argv[3], 640, 360)]
F = 30
out = sys.stdout.buffer
sys.stdout = sys.stderr
P = []
H = []
Q = collections.deque()
cv = threading.Condition()
drop = [0] * 3


def eof():
    while sys.stdin.buffer.read(1):
        pass
    for p in P:
        try:
            p.stop()
        except Exception:
            pass
    os._exit(0)


threading.Thread(target=eof, daemon=True).start()
have = {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
miss = [n for n, s, _, _ in C if s not in have]
if miss:
    print("CAMERAS NOT FOUND:", miss, file=sys.stderr, flush=True)
    os._exit(4)
try:
    for n, s, w, h in C:
        p = rs.pipeline()
        c = rs.config()
        c.enable_device(s)
        c.enable_stream(rs.stream.color, w, h, rs.format.rgb8, F)
        c.enable_stream(rs.stream.depth, w, h, rs.format.z16, F)
        pr = p.start(c)
        P.append(p)
        k = pr.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        H.append(
            dict(
                name=n,
                serial=s,
                W=w,
                H=h,
                K=[k.fx, 0, k.ppx, 0, k.fy, k.ppy, 0, 0, 1],
                coeffs=k.coeffs,
                scale=pr.get_device().first_depth_sensor().get_depth_scale(),
            )
        )
except Exception as e:
    print("CAMERA ERROR (another program may be using it):", repr(e), file=sys.stderr, flush=True)
    os._exit(5)


def cam(j):
    p = P[j]
    al = rs.align(rs.stream.color)
    try:
        for _ in range(30):
            p.wait_for_frames(5000)
        while True:
            f = al.process(p.wait_for_frames(5000))
            a = f.get_color_frame()
            d = f.get_depth_frame()
            r = struct.pack(
                "<qqqddd",
                j,
                a.get_frame_number(),
                d.get_frame_number(),
                a.get_timestamp(),
                d.get_timestamp(),
                time.time(),
            )
            x = (j, r, np.asanyarray(a.get_data()).tobytes(), np.asanyarray(d.get_data()).tobytes())
            with cv:
                w = [y for y in Q if y[0] == j]
                if len(w) > 2:
                    Q.remove(w[0])
                    drop[j] += 1
                Q.append(x)
                cv.notify()
    except Exception as e:
        print("CAMERA STOPPED", C[j][0], repr(e), file=sys.stderr, flush=True)
        os._exit(6)


out.write(json.dumps(dict(fps=F, cams=H)).encode().ljust(8192))
out.flush()
[threading.Thread(target=cam, args=(j,), daemon=True).start() for j in range(3)]
print("CAMERAS ON", file=sys.stderr, flush=True)
while True:
    with cv:
        while not Q:
            cv.wait()
        x = Q.popleft()
    for b in x[1:]:
        out.write(b)
    out.flush()
