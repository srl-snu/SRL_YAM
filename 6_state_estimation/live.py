"""Live tracking of the parts of one object with the top camera and both wrist cameras, during teleop.

  python live.py                      real cameras and robot joints (read only: no command is ever sent to the robot)
  python live.py --rec REC FRAME      rehearsal: a recording (.raw3) played at real speed from picture FRAME
Choose the object with OBJ=NAME (objects/NAME.json, default lamp). In the window: q = stop.
"""

import argparse
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from multiprocessing import get_context, shared_memory

import numpy as np

import config
from config import CHECK_BOXES, HERE, ROBOT_PC, SSH, WINDOW_VIEW, WORK, robot_command

SL = 16
WH = [(1280, 720), (640, 360), (640, 360)]
SZ = [w * h * 5 for w, h in WH]
NM = ['top', 'w0', 'w1']
OBJ = os.environ.get('OBJ', 'lamp')
PARTS = list(json.load(open(HERE + f'objects/{OBJ}.json'))['parts'])
NP = len(PARTS)
COL = dict(
    zip(
        PARTS,
        [
            (0, 200, 255),
            (0, 255, 0),
            (255, 80, 255),
            (255, 200, 0),
            (80, 120, 255),
            (0, 255, 220),
            (200, 160, 255),
            (120, 255, 120),
        ],
    )
)
VM = WORK + f'cache/view_{OBJ}.npz'
REF = WORK + 'cache/top_reference.npz'
STN = ['seen', 'covered', 'held', 'lost']


class Shm:
    """pictures of the last moments and the newest result, shared between the programs"""

    META = np.dtype([('seq', 'i8'), ('tc', 'f8'), ('nc', 'i8'), ('rx', 'f8')])
    RES = np.dtype(
        [
            ('seq', 'i8'),
            ('slot', 'i8', 3),
            ('P', 'f8', (NP, 4, 4)),
            ('Tc', 'f8', (3, 4, 4)),
            ('camok', 'i4', 3),
            ('st', 'i4', NP),
            ('conf', 'f4', NP),
            ('sure', 'f4', NP),
            ('rate', 'f4'),
            ('delay', 'f4'),
            ('ms', 'f4'),
            ('skip', 'i4'),
            ('n', 'i4'),
            ('t', 'f8'),
            ('msg', 'S120'),
            ('grasp', 'i4', 2),
        ]
    )

    def __init__(s, name=None):
        n = sum(z * SL for z in SZ) + 3 * SL * s.META.itemsize + s.RES.itemsize + 4096
        s.m = shared_memory.SharedMemory(create=name is None, size=n, name=name)
        o = 0
        s.pic = []
        for z, (w, h) in zip(SZ, WH):
            s.pic.append(
                [
                    (
                        np.ndarray((h, w, 3), 'u1', s.m.buf, o + k * z),
                        np.ndarray((h, w), '<u2', s.m.buf, o + k * z + w * h * 3),
                    )
                    for k in range(SL)
                ]
            )
            o += z * SL
        s.meta = np.ndarray((3, SL), s.META, s.m.buf, o)
        o += s.meta.nbytes
        s.res = np.ndarray((1,), s.RES, s.m.buf, o)
        if name is None:
            s.meta[:] = np.zeros(1, s.META)
            s.meta['seq'] = -1
            s.res[:] = np.zeros(1, s.RES)
            s.res['seq'] = -1


def readinto(f, mv):
    n = 0
    while n < len(mv):
        k = f.readinto(mv[n:])
        if not k:
            return False
        n += k
    return True


def reader(cmd, name, cnt, hdr, stop, log):
    """camera pictures from the pipe into the shared memory"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.setpgrp()
    S = Shm(name)
    p = subprocess.Popen(cmd['args'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, 'w'), bufsize=0)
    try:
        import fcntl

        fcntl.fcntl(p.stdout, 1031, 1 << 20)
    except Exception:
        pass
    if cmd.get('code'):
        p.stdin.write(cmd['code'])
        p.stdin.flush()
    f = p.stdout
    h = bytearray(8192)
    if not readinto(f, memoryview(h)):
        stop.value = 2
        return
    hdr[:] = bytes(h)
    b = bytearray(48)
    k = [0, 0, 0]
    while not stop.value:
        if not readinto(f, memoryview(b)):
            stop.value = stop.value or 2
            break
        j, nc, nd = struct.unpack('<qqq', b[:24])
        tc, td, th = struct.unpack('<ddd', b[24:])
        s = k[j] % SL
        S.meta['seq'][j, s] = -1
        w, h_ = WH[j]
        mv = S.m.buf
        o = sum(SZ[i] * SL for i in range(j)) + s * SZ[j]
        if not readinto(f, mv[o : o + SZ[j]]):
            stop.value = stop.value or 2
            break
        S.meta['tc'][j, s] = tc / 1000
        S.meta['nc'][j, s] = nc
        S.meta['rx'][j, s] = time.time()
        S.meta['seq'][j, s] = k[j]
        k[j] += 1
        cnt[j] = k[j]
    try:
        p.stdin.close()
        p.wait(3)
    except Exception:
        p.kill()


def viewer(name, hdr, stop, click, o):
    """the window: three pictures with outlines, one line per part"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import cv2

    os.nice(5)
    S = Shm(name)
    z = np.load(VM)
    mesh = {p: (z[p + '_v'], z[p + '_f']) for p in PARTS}
    cv2.setNumThreads(2)
    sel = [None]
    H = json.loads(bytes(hdr[:]).decode().strip().strip('\0'))
    Ks = [np.array(c['K']).reshape(3, 3) for c in H['cams']]
    Ds = [np.array(c['coeffs'], float) for c in H['cams']]
    BT = z['BT']
    X0, Y0, W0, H0 = WINDOW_VIEW
    TW = 1500
    k0 = TW / W0
    TH = int(H0 * k0)
    PW = 520
    W1 = TW // 2
    H1 = W1 * 9 // 16
    font = cv2.FONT_HERSHEY_SIMPLEX
    win = OBJ.replace('_', ' ') + ', live'
    last = -1
    lt = 0

    def mouse(ev, x, y, fl, _):
        if ev == cv2.EVENT_LBUTTONDOWN and sel[0] is not None and x < TW and y < TH:
            click[1], click[2] = X0 + x / k0, Y0 + y / k0
            click[0] = sel[0] + 1
            sel[0] = None

    if o.window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, TW + PW, TH + H1)
        cv2.setMouseCallback(win, mouse)
    while not stop.value:
        r = S.res[0].copy()
        if r['seq'] == last:
            if o.window and cv2.waitKey(3) & 255 == ord('q'):
                stop.value = 1
            else:
                time.sleep(0.002)
            continue
        last = int(r['seq'])
        im = [cv2.cvtColor(S.pic[j][int(r['slot'][j])][0], cv2.COLOR_RGB2BGR) for j in range(3)]
        for j in range(3):
            if not r['camok'][j]:
                continue
            q = 2 if j == 0 else 1
            for i, p in enumerate(PARTS):
                if r['st'][i] == 3:
                    continue
                V, Fa = mesh[p]
                T = np.linalg.inv(r['Tc'][j]) @ r['P'][i]
                v = V @ T[:3, :3].T + T[:3, 3]
                if v[:, 2].min() < 0.02:
                    continue
                uv = cv2.projectPoints(v.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Ks[j], Ds[j])[0][:, 0]
                far = (np.hypot(v[:, 0], v[:, 1]) / v[:, 2] > 1.4)[Fa].any(
                    1
                )  # far outside the picture the lens formula folds back
                if far.all():
                    continue
                uv = np.clip(uv, -3900, 3900)
                if abs(uv).max() > 4000:
                    continue
                t = uv[Fa[~far]]
                m = np.zeros(im[j].shape[:2], np.uint8)
                for tri in np.round(t * 4).astype(np.int32):
                    cv2.fillConvexPoly(m, tri, 255, cv2.LINE_8, 2)
                c = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                cv2.drawContours(im[j], c, -1, COL[p] if r['st'][i] != 1 else (170, 170, 170), 2, cv2.LINE_AA)
        out = np.full((TH + H1, TW + PW, 3), 28, np.uint8)
        out[:TH, :TW] = cv2.resize(im[0][Y0 : Y0 + H0, X0 : X0 + W0], (TW, TH))
        out[TH:, :W1] = cv2.resize(im[1], (W1, H1))
        out[TH:, W1 : 2 * W1] = cv2.resize(im[2], (W1, H1))
        T = lambda s_, x, y, c=(235, 235, 235), f=0.8, w=2: cv2.putText(out, s_, (x, y), font, f, c, w, cv2.LINE_AA)
        T('left wrist', 12, TH + 30)
        T('right wrist', W1 + 12, TH + 30)
        x = TW + 24
        T('%.0f per second' % r['rate'], x, 50, (255, 255, 255), 1.1)
        T('%.0f ms after the picture' % r['delay'], x, 85, (200, 200, 200), 0.7, 1)
        y = 150
        dy = min(180, (TH + H1 - 420) // NP)
        for i, p in enumerate(PARTS):
            st = STN[int(r['st'][i])]
            c = (60, 60, 255) if st == 'lost' else (255, 255, 255)
            Q = BT[0] @ r['P'][i]
            q = Q[:3, 3] * 100
            up = np.degrees(np.arccos(np.clip(abs(Q[2, 1]), 0, 1)))
            hd = np.degrees(np.arctan2(Q[1, 1], Q[0, 1]))
            T('%d' % (i + 1), x, y, COL[p], 0.9)
            T(p, x + 36, y, COL[p], 1.1)
            T(st, x + 190, y, c, 1.0)
            if st != 'lost':
                T('x %.1f  y %.1f  z %.1f cm' % tuple(q), x + 36, y + 40, (230, 230, 230), 0.75, 1)
                T('tilt %.0f deg   heading %.0f deg' % (up, hd), x + 36, y + 74, (230, 230, 230), 0.75, 1)
                dy >= 120 and T('confidence %.0f%%' % (100 * r['conf'][i]), x + 36, y + 108, (170, 170, 170), 0.65, 1)
                r['sure'][i] < 1 and T('angle unsure', x + 320, y, (0, 190, 255), 0.7, 2)
            y += dy
        T('positions from the left arm base', x, y, (150, 150, 150), 0.6, 1)
        y += 40
        T('saved: %d pictures' % r['n'], x, y, (200, 200, 200), 0.7, 1)
        y += 30
        T('skipped: %d' % r['skip'], x, y, (200, 200, 200), 0.7, 1)
        y += 50
        T('wrong part? press its number,', x, y, (150, 150, 150), 0.6, 1)
        T('then click it in the top picture', x, y + 26, (150, 150, 150), 0.6, 1)
        T('q = stop', x, y + 62, (150, 150, 150), 0.6, 1)
        msg = r['msg'].decode(errors='ignore')
        if sel[0] is not None:
            msg = 'click the ' + PARTS[sel[0]]
        for k, l in enumerate([msg[a : a + 38] for a in range(0, len(msg), 38)][:3]):
            T(l, x, y + 110 + 28 * k, (80, 200, 255), 0.65, 1)
        if o.shots and time.time() - lt > 2:
            lt = time.time()
            cv2.imwrite(f'{o.shots}/view_{last:06d}.jpg', out)
        if o.window:
            cv2.imshow(win, out)
            key = cv2.waitKey(1) & 255
            if key == ord('q'):
                stop.value = 1
            if 49 <= key < 49 + NP:
                sel[0] = key - 49
            if key == 27:
                sel[0] = None


class Joints(threading.Thread):
    """joint readings from ONE connection, only reading"""

    def __init__(s, cmd, A, log, raw):
        super().__init__(daemon=True)
        s.A = A
        s.last = 0.0
        s.n = 0
        s.msg = ''
        s.lk = threading.Lock()
        s.raw = open(raw, 'wb')
        s.p = subprocess.Popen(cmd['args'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, 'w'))
        s.end = False
        s.B = {'left': [], 'right': []}
        [s.p.stdin.write(cmd['code']), s.p.stdin.flush()] if cmd.get('code') else None
        s.start()

    def run(s):
        f = s.p.stdout
        n = struct.calcsize('<iqddi')
        while True:
            b = f.read(n)
            if len(b) < n:
                break
            k, _, t, ta, m = struct.unpack('<iqddi', b)
            if k not in (9, 30) or not 0 < m < 100000:
                s.msg = 'joint stream unreadable'
                break
            d = f.read(m)
            s.raw.write(b + d)
            if k == 9:
                j = json.loads(d)
                with s.lk:
                    for a in s.B:
                        if a in j:
                            s.B[a].append((t, j[a]['pos']))
                    s.last = t
                    s.n += 1
        s.end = True

    def take(s):
        with s.lk:
            for a, L in s.B.items():
                for t, p in L:
                    s.A.add(a, t, np.array(p))
                L.clear()


def offset():
    """clock of this computer minus clock of the robot computer, and the round trip time"""
    p = subprocess.Popen(
        [
            *SSH,
            ROBOT_PC,
            "python3 -u -c \"import sys,time\nfor l in sys.stdin: print(time.time(),flush=True)\"",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    r = []
    for _ in range(40):
        a = time.time()
        p.stdin.write(b'x\n')
        p.stdin.flush()
        t = float(p.stdout.readline())
        b = time.time()
        r.append((b - a, (a + b) / 2 - t))
    p.stdin.close()
    p.wait(3)
    return min(r)[1], min(r)[0]


def quat(M):
    from scipy.spatial.transform import Rotation as Ro

    return Ro.from_matrix(M[:3, :3]).as_quat()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rec', nargs=2, metavar=('REC', 'FRAME'), help='play a recording instead of the real cameras')
    ap.add_argument('--name', default=time.strftime('live_%Y%m%d_%H%M%S'), help='folder name under $SE_WORK/live')
    ap.add_argument('--sec', type=float, default=0, help='stop after this many seconds')
    ap.add_argument('--hide', action='store_true', help='no window')
    ap.add_argument('--shots', help='save the window picture every 2 s into this folder')
    o = ap.parse_args()
    o.window = not o.hide
    config.check(robot=not o.rec)
    D = WORK + 'live/' + o.name
    os.makedirs(D)
    os.makedirs(WORK + 'cache', exist_ok=True)
    o.shots and os.makedirs(o.shots, exist_ok=True)
    import warnings

    warnings.filterwarnings('ignore')
    print('loading the tracker ...', flush=True)
    import torch
    from start import Start, cameras
    from tracker import Tracker
    from arm import Arms

    A = Arms()
    A.log = {}
    setup = config.setup()
    cams = cameras(setup)
    warm = Tracker(cams, A)
    first = Start(cams)  # loads and compiles everything before the pictures start
    if not os.path.exists(VM):
        from tracker import NAMES, small

        np.savez(
            VM,
            BT=np.stack([A.r['left']['BT'], A.r['right']['BT']]),
            **{f'{p}_{k}': x for p in NAMES for k, x in zip('vf', small(p, 500))},
        )
    ctx = get_context('spawn')
    S = Shm()
    stop = ctx.Value('i', 0)
    cnt = ctx.Array('q', 3)
    hdr = ctx.Array('c', 8192, lock=False)
    click = ctx.Array('d', 3)
    if o.rec:
        py = sys.executable
        T0 = o.T0 = time.time() + 6
        a = ['-u', HERE + 'play.py']
        cc = dict(args=[py, *a, 'cams', o.rec[0], o.rec[1], str(T0)])
        jc = dict(args=[py, *a, 'joints', o.rec[0], o.rec[1], str(T0)])
        off = None
    else:
        off, rtt = offset()
        print('clock difference to the robot computer %.1f ms (+-%.1f)' % (off * 1000, rtt * 500), flush=True)
        cc = robot_command('cameras.py', *[c['serial'] for c in setup['cameras']['cams']])
        jc = robot_command('joints.py', config.ROBOT_PORT)
    J = Joints(jc, A, D + '/joints.log', D + '/joints_all.bin')
    t0 = time.time()
    while J.n < 20 and not J.end and time.time() - t0 < 20:
        time.sleep(0.05)
    if J.n < 20:
        S.m.close()
        S.m.unlink()
        sys.exit('NO JOINT READINGS. Is teleop running?  ' + open(D + '/joints.log').read()[-300:])
    rd = ctx.Process(target=reader, args=(cc, S.m.name, cnt, hdr, stop, D + '/cameras.log'))
    rd.start()
    t0 = time.time()
    try:
        while min(cnt[:]) < 3 and not stop.value and time.time() - t0 < 30:
            time.sleep(0.05)
        if min(cnt[:]) < 3:
            raise SystemExit('NO PICTURES. ' + open(D + '/cameras.log').read()[-300:])
        run(
            o,
            D,
            S,
            J,
            A,
            setup,
            json.loads(bytes(hdr[:]).decode().strip().strip('\0')),
            cnt,
            hdr,
            stop,
            click,
            off,
            ctx,
            warm,
            first,
            torch,
        )
    finally:
        stop.value = stop.value or 1
        time.sleep(0.2)
        try:
            J.p.stdin.close()
            J.p.terminate() if o.rec else J.p.wait(3)
        except Exception:
            J.p.kill()
        rd.join(5)
        rd.is_alive() and rd.terminate()
        S.m.close()
        S.m.unlink()


def checkup(T, S, sl, ref):
    """have cameras or calibration moved?  top: fixed frame of the table against the reference picture; wrists: height and tilt of the table seen by each wrist camera, through joints and calibration"""
    import cv2

    g = cv2.cvtColor(S.pic[0][sl[0]][0], cv2.COLOR_RGB2GRAY)
    W = []
    B = CHECK_BOXES
    z = np.load(ref) if os.path.exists(ref) else None
    o = []
    if z is None:
        np.savez(ref, g=g)
        o.append('top reference picture stored')
    else:
        e = lambda x: cv2.GaussianBlur(
            cv2.magnitude(cv2.Sobel(x.astype(np.float32), 5, 1, 0), cv2.Sobel(x.astype(np.float32), 5, 0, 1)),
            (0, 0),
            1.5,
        )
        v = [
            cv2.phaseCorrelate(
                e(z['g'][y : y + h, x : x + w]), e(g[y : y + h, x : x + w]), cv2.createHanningWindow((w, h), 5)
            )
            for x, y, w, h in B
        ]
        s = [float(np.hypot(*a)) for a, _ in v]
        o.append('top camera moved %.1f px' % max(s))
        max(s) > 2 and W.append('TOP CAMERA MOVED (%.1f px)' % max(s))
    n = T.table[:3].cpu().numpy()
    d = float(T.table[3])
    for ci in (1, 2):
        if T.dead[ci]:
            o.append(NM[ci] + ': no joints')
            continue
        m = (T.D[ci] > 0.08) & (T.D[ci] < 0.45) & (T.K[ci] < 0.05) & (T.R[ci] == 0) & T.ontable(T.P3[ci], -0.03)
        P = T.P3[ci][m].cpu().numpy()
        P = P[abs(P @ n + d) < 0.04]
        P = P[:: max(1, len(P) // 4000)]
        if len(P) < 2500:
            o.append(NM[ci] + ': too little table in view')
            continue
        c = np.median(P, 0)
        for _ in range(3):
            q = P - c
            nn = np.linalg.svd(q, full_matrices=False)[2][2]
            r = abs((P - c) @ nn)
            P = P[r < max(0.003, 2 * np.median(r))]
            c = P.mean(0)
        nn *= np.sign(nn @ n)
        ht = 1000 * (c @ n + d)
        ti = np.degrees(np.arccos(min(1, nn @ n)))
        o.append('%s: table %.1f mm, %.1f deg off' % (NM[ci], ht, ti))
        W.append((ci, ht, ti))
    return o, W


def run(o, D, S, J, A, setup, h, cnt, hdr, stop, click, off, ctx, T, first, torch):
    if off is None:
        from recording import rec3

        off = o.T0 - rec3(o.rec[0])[1][0][int(o.rec[1])]['tc'] / 1000
    for a, b in zip(setup['cameras']['cams'], h['cams']):
        if a['serial'] != b['serial'] or np.abs(np.array(a['K']) - np.array(b['K'])).max() > 0.5:
            raise SystemExit('camera %s is not the calibrated one' % a['name'])
    vw = ctx.Process(
        target=viewer,
        args=(S.m.name, hdr, stop, click, argparse.Namespace(window=o.window, shots=o.shots)),
        daemon=True,
    )
    po = lambda t: [np.eye(4)] + [A.cam(u, x) for u, x in zip(NM[1:], t[1:])]

    def pick(seq):
        """wrist pictures nearest in time to this top picture; waits a moment when a nearer one is still on its way"""
        sl = [seq % SL]
        t0 = S.meta['tc'][0, sl[0]]
        e = time.time() + 0.012
        t = [t0]
        for j in (1, 2):
            while S.meta['tc'][j, (cnt[j] - 1) % SL] + 0.0167 < t0 and time.time() < e:
                time.sleep(0.0005)
            k = [(abs(S.meta['tc'][j, q % SL] - t0), q) for q in range(max(0, cnt[j] - 6), cnt[j])]
            q = min(k)[1] % SL
            sl.append(q)
            t.append(S.meta['tc'][j, q])
        e = time.time() + 0.010
        while J.last < max(t) + 0.003 and time.time() < e and not J.end:
            time.sleep(0.0005)
        J.take()
        return sl, [float(x) for x in t]

    fr = lambda sl: [S.pic[j][k] for j, k in enumerate(sl)]
    # start: find the parts by themselves
    print('looking for the parts ...', flush=True)
    t1 = time.time()
    sl, t = pick(cnt[0] - 1)
    F0 = [(a.copy(), b.copy()) for a, b in fr(sl)]
    X = first.poses(*F0[0])
    first.E.clear()
    torch.cuda.empty_cache()
    T.start({p: X[p] @ T.Cp0[p] for p in PARTS})
    T.pG = None
    T.G = {}
    print('found in %.1f s' % (time.time() - t1), flush=True)
    cf = open(D + '/poses.csv', 'w', buffering=1 << 16)
    jf = open(D + '/joints.csv', 'w', buffering=1 << 16)
    cf.write(
        'frame,time,part,state,confidence,'
        + ','.join(f'{a}_{k}' for a in ('left', 'right') for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'))
        + ',delay_ms,angle_sure\n'
    )
    jf.write(
        'frame,time,'
        + ','.join(f'{a}_{k}' for a in ('left', 'right') for k in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'))
        + '\n'
    )
    json.dump(
        dict(
            cameras=h['cams'],
            left_base_T_top=A.r['left']['BT'].tolist(),
            right_base_T_top=A.r['right']['BT'].tolist(),
            clock_offset_s=float(off),
            recording=o.rec,
        ),
        open(D + '/info.json', 'w'),
        indent=1,
    )
    open(D + '/README.txt', 'w').write(DOC)
    subprocess.Popen(
        [sys.executable, HERE + 'save_pictures.py', D, '/dev/shm/' + S.m.name.lstrip('/')],
        stdout=open(D + '/pictures.log', 'w'),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )  # saves every camera picture
    last = cnt[0] - 1
    n = skip = 0
    chk = []
    vq = []
    ms = []
    dl = []
    tt = []
    msg = ''
    t_end = time.time() + o.sec if o.sec else 1e18
    warn = []
    vw.start()
    import gc

    gc.collect()
    gc.freeze()
    gc.disable()
    wl = time.time()
    wh = []
    while not stop.value and time.time() < t_end:
        c = cnt[0]
        if c - 1 <= last:
            if time.time() - wl > 1.5:
                msg = 'NO NEW PICTURES'
                S.res['msg'][0] = msg.encode()
                S.res['seq'][0] += 1
                wl = time.time()
            time.sleep(0.0004)
            continue
        seq = c - 1
        miss = int(S.meta['nc'][0, seq % SL] - S.meta['nc'][0, last % SL]) - 1 if n and seq - last < SL else 0
        skip += max(miss, 0) if n > 1 else 0
        wh.append(miss)
        last = seq
        wl = time.time()
        sl, t = pick(seq)
        a = time.perf_counter()
        if click[0]:
            p = PARTS[int(click[0]) - 1]
            u, v = click[1], click[2]
            click[0] = 0
            K = np.array(h['cams'][0]['K']).reshape(3, 3)
            d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            nn = T.table[:3].cpu().numpy()
            q = d * (-(float(T.table[3]) - 0.02) / (nn @ d))
            k = T.st[p]
            k['X'] = k['X'][:1].copy()
            k['X'][0, :3, 3] = q - k['X'][0, :3, :3] @ T.cenN[p]
            k.update(S=np.zeros(1), src=np.zeros(1, int), agree=0.0, sup=0.0, good=T.i, cg=q, c3=q, low=30)
            T.tch[p] = T.i
            T.job = None
            T.one = False
            T.st.pop('joint', None)
            T.J.clear()
            T.last = None
            T.rj = None
            msg = 'searching the ' + p
        T.step(fr(sl), t, po(t))
        e = time.time()
        ms.append(1000 * (time.perf_counter() - a))
        dl.append(1000 * (e - off - t[0]))
        tt.append(e)
        n += 1
        P = [T.pose(p) for p in PARTS]
        st = [T.status(p) for p in PARTS]
        r = np.zeros(1, S.RES)
        r['slot'][0] = sl
        r['P'][0] = P
        r['Tc'][0] = T.TiN
        r['camok'][0] = [not x for x in T.dead]
        r['st'][0] = [STN.index(x) for x, _ in st]
        r['conf'][0] = [c_ for _, c_ in st]
        sure = [T.sure(p) for p in PARTS]
        r['sure'][0] = sure
        w = tt[-31:]
        r['rate'] = (len(w) - 1) / (w[-1] - w[0]) if len(w) > 1 else 0
        r['delay'] = np.median(dl[-30:])
        r['ms'] = ms[-1]
        r['skip'] = skip
        r['n'] = n
        r['t'] = t[0]
        r['seq'] = S.res['seq'][0]
        if n in (10, 20, 30, 40, 50):
            chk.append(checkup(T, S, sl, REF))
            vq.append([A.q(a_, t[0]) for a_ in ('left', 'right')])
        if n == 60:
            L = chk[-1][0]
            warn = [w_ for w_ in chk[-1][1] if isinstance(w_, str)]
            for ci, nm, h0 in (
                (1, 'LEFT WRIST', setup['wrist_table_height_mm']['w0']),
                (2, 'RIGHT WRIST', setup['wrist_table_height_mm']['w1']),
            ):  # h0: table height seen on the day of the calibration, arms at rest
                m_ = [
                    (h_ - h0, ti)
                    for _, W_ in chk
                    for c_, h_, ti in [w_ for w_ in W_ if not isinstance(w_, str)]
                    if c_ == ci
                ]
                q_ = [v_[ci - 1] for v_ in vq]
                still = all(v_ is not None for v_ in q_) and np.ptp(np.array(q_), 0).max() < 0.02
                if not still or len(m_) < 3:
                    L.append(nm.lower() + ': arm moving or table not in view, not checked')
                    continue
                a_, b_ = np.median(m_, 0)
                L.append('%s: %.1f mm, %.1f deg from the calibration day' % (nm.lower(), a_, b_))
                (abs(a_) > 6 or b_ > 3.5) and warn.append('%s CAMERA OR ARM OFF (%.0f mm, %.1f deg)' % (nm, a_, b_))
            print('start-up check:', ' | '.join(L), flush=True)
            print('WARNING: ' + '; '.join(warn) if warn else 'cameras and calibration look unchanged', flush=True)
            msg = '; '.join(warn)
            json.dump(dict(check=L, warnings=warn), open(D + '/check.json', 'w'))
        if n % 30 == 0 and not warn:
            b = [p for p, x in zip(PARTS, st) if x[0] == 'lost']
            msg = 'lost: ' + ', '.join(b) if b else ''
        if J.end or J.last < t[0] - 0.3:
            msg = 'NO JOINT READINGS: wrist cameras not used'
        r['msg'][0] = msg.encode()[:119]
        S.res[0] = r[0]
        S.res['seq'][0] = r['seq'][0] + 1
        fn = int(S.meta['nc'][0, sl[0]])
        for p, X_, (s_, c_), u_ in zip(PARTS, P, st, sure):
            B = [A.base(a_, X_) for a_ in ('left', 'right')]
            cf.write(
                '%d,%.4f,%s,%s,%.2f,' % (fn, t[0], p, s_, c_)
                + ','.join('%.5f' % v for b in B for v in (*b[:3, 3], *quat(b)))
                + ',%.1f,%d\n' % (dl[-1], u_)
            )
        q = [A.q(a_, t[0], False) for a_ in ('left', 'right')]
        jf.write(
            '%d,%.4f,' % (fn, t[0])
            + ','.join('' if x is None else ','.join('%.5f' % v for v in x) if len(x) == 7 else '' for x in q)
            + '\n'
        )
        if n % 300 == 0:
            x = np.array(tt[-300:])
            print(
                '%d pictures, %.1f per second, skipped %d, tracking %.1f ms (slowest of 100: %.1f), picture to pose %.0f ms (95%%: %.0f), %s'
                % (
                    n,
                    299 / (x[-1] - x[0]),
                    skip,
                    np.median(ms[-300:]),
                    np.percentile(ms[-300:], 99),
                    np.median(dl[-300:]),
                    np.percentile(dl[-300:], 95),
                    {p: x_[0] for p, x_ in zip(PARTS, st)},
                ),
                flush=True,
            )
    cf.close()
    jf.close()
    J.raw.flush()
    s = dict(
        pictures=n,
        skipped=skip,
        skipped_percent=100 * skip / max(1, n + skip),
        rate=(n - 1) / (tt[-1] - tt[0]) if n > 1 else 0,
        track_ms={k: float(np.percentile(ms[30:] or [0], k)) for k in (50, 95, 99, 100)},
        delay_ms={k: float(np.percentile(dl[30:] or [0], k)) for k in (50, 95, 99, 100)},
        gpu_shared=subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .split('\n'),
    )
    json.dump(s, open(D + '/speed.json', 'w'), indent=1)
    np.savez(D + '/timing.npz', ms=ms, delay=dl, end=tt, miss=wh)
    open(D + '/events.txt', 'w').write('\n'.join(' '.join(map(str, x)) for x in T.ev))
    print('SAVED', D, json.dumps(s), flush=True)


DOC = """Object parts, tracked live. One line per part and picture in poses.csv, one line per picture in joints.csv.

poses.csv
  frame        number of the top camera picture
  time         when that picture was taken (seconds, clock of the robot computer)
  part         name in objects/NAME.json
  state        seen, covered (hidden, last pose kept), held (by a gripper), lost (do not use the pose)
  confidence   0 to 1: share of the part's visible outline and depth that agrees with the pictures
  left_*       pose in the base frame of the left arm:  x y z in metres, qx qy qz qw rotation
  right_*      the same pose in the base frame of the right arm
  delay_ms     from taking the picture until the pose was ready
  angle_sure   1: the pictures show the angle; 0: the angle can be off by 10 deg or more without the pictures showing it
  The pose is that of the part's mesh file.

joints.csv     both arms at the time of the picture: six joints in radians, gripper 0 (closed) to 1 (open)
joints_all.bin every joint reading that arrived (about 100 per second)
pictures.raw3  every camera picture (play it again with live.py --rec)
info.json      camera data, both arm bases, clock difference      check.json  start-up check
speed.json     rate, skipped pictures, delay                      events.txt  grasps, releases, changed guesses
"""
if __name__ == '__main__':
    main()
