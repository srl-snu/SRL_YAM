"""capture.py left|right SESSION [--shots N] [--sweep SEC]: pictures for the hand-eye calibration, during teleop.

READ ONLY towards the robot: nothing here moves an arm. The window says which way to move the wrist camera over the board and
takes a shot by itself when the view is useful and the arm holds still. Start with both arms down (the top camera must see
the whole board). Move the board and run it again for a second board place; --sweep films a slow motion, for the time offset
between joints and pictures. Keys: q quit, u drop the last shot.
"""

import argparse
import collections
import json
import os
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('arm', choices=['left', 'right'])
ap.add_argument('session', help='folder name under $SE_WORK/calibration/sessions')
ap.add_argument('--shots', type=int, default=30, help='shots per arm, all board places together')
ap.add_argument('--sweep', type=float, default=0, help='film a slow motion for SEC seconds instead')
ap.add_argument('--headless', action='store_true', help='no window')
a = ap.parse_args()
import board as bl
import config
import guide
import handeye as he

config.check(robot=True)
SETUP = config.setup()
START = {k: np.array(v) for k, v in SETUP['board_start'].items()}  # rough, by ruler


def corn(g):
    c, i, m = bl.corners(g, 1)
    return (c, i, m) if i is not None and len(i) >= 45 else bl.corners(g, 2)


OUT = config.WORK + f'calibration/sessions/{a.session}/'
os.makedirs(OUT, exist_ok=True)
W, H = 1280, 720
WC = {'left': 1, 'right': 2}[a.arm]
S = dict(img=[None] * 3, t=[0] * 3, seen=[0] * 3, info=[None] * 3, note='')
J = collections.deque(maxlen=2000)
lock = threading.Lock()
alive = [True]
proc = [None]


def cmd():
    serials = ' '.join(c['serial'] for c in SETUP['cameras']['cams'])
    return [
        *config.SSH,
        '-o',
        'ServerAliveInterval=2',
        '-o',
        'ServerAliveCountMax=2',
        '-c',
        'aes128-gcm@openssh.com',
        config.ROBOT_PC,
        f'nice -n5 {config.ROBOT_PC_PY} -c "import sys;exec(sys.stdin.read())" {serials} {config.ROBOT_PORT}',
    ]


def reader():
    while alive[0]:  # if the link or a camera program dies it is started again; shots already taken are on disk
        p = subprocess.Popen(
            cmd(),
            stdin=open(config.HERE + 'robot_pc/calibration_stream.py'),
            stdout=subprocess.PIPE,
            stderr=open(OUT + 'stream.log', 'a'),
        )
        proc[0] = p
        hs = struct.calcsize('<iqddi')
        try:
            while alive[0]:
                h = p.stdout.read(hs)
                if len(h) < hs:
                    break
                k, n, t, ta, L = struct.unpack('<iqddi', h)
                b = p.stdout.read(L)
                if len(b) < L:
                    break
                with lock:
                    if k < 3:
                        S['img'][k] = np.frombuffer(b, np.uint8).reshape(H, W)
                        S['t'][k] = t
                        S['seen'][k] = time.time()
                        hist[k].append((t, S['img'][k]))
                    elif k == 9:
                        J.append((t, ta, time.time(), json.loads(b)))
                    elif 20 <= k < 23:
                        d = json.loads(b)
                        S['info'][k - 20] = (np.array(d['K']).reshape(3, 3), np.array(d['dist']))
                    elif k == 30:
                        S['note'] = b.decode()
                        print('  [stream]', S['note'], flush=True)
        finally:
            p.kill()
        if alive[0]:
            S['note'] = 'link lost, reconnecting'
            time.sleep(1.0)


hist = [collections.deque(maxlen=8), collections.deque(maxlen=14), collections.deque(maxlen=14)]
threading.Thread(target=reader, daemon=True).start()
Q = np.array([[0, 0, 0], [0.28, 0, 0], [0.28, 0.18, 0], [0, 0.18, 0]])
EZ = dict(u=None, score=0.0, hint='')


def rows(side, since):
    r = [(t, j[side]) for t, ta, tr, j in list(J) if tr > since and side in j]
    return (
        (
            np.array([x[0] for x in r]),
            np.array([x[1]['pos'] for x in r]),
            np.array([np.r_[x[1]['pos'], x[1].get('vel', []), x[1].get('eff', [])] for x in r]),
        )
        if r
        else (np.zeros(0), np.zeros((0, 7)), np.zeros((0, 21)))
    )


flash = 0


def problem():
    now = time.time()
    for k, n in ((WC, 'wrist camera'), (0, 'top camera')):
        if now - S['seen'][k] > 1.0:
            return f'{n}: no picture'
    if not J or now - J[-1][2] > 0.3:
        return 'no joint readings'
    j = J[-1][3]
    if j.get('estop'):
        return 'software stop is active on the robot server'
    if a.arm not in j:
        return 'no reading for this arm'
    v = rows(a.arm, now - 1.5)[2]
    if len(v) > 30 and np.ptp(v, 0).max() == 0:
        return 'joint readings are frozen: do not trust them'
    t = [x[0] for x in list(J)[-20:]]
    if max(t) == min(t) and len(t) >= 20:
        return 'robot server stopped updating'
    return ''


if a.sweep:
    print(f'SWEEP: move the {a.arm} arm slowly from side to side and tilt it, board in view, {a.sweep:.0f} s')
    F = []
    t0 = time.time()
    last = 0
    while problem() and time.time() - t0 < 30:
        time.sleep(0.1)

    def show(im, big, sub, col):
        if a.headless or im is None:
            return
        v = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(v, (0, 0), (W, 170), (0, 0, 0), -1)
        fs = min(2.4, 2.4 * 1240 / cv2.getTextSize(big, 0, 2.4, 6)[0][0])
        cv2.putText(v, big, (20, 85), 0, fs, col, 6, cv2.LINE_AA)
        cv2.putText(v, sub, (20, 150), 0, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow('hand-eye', v)
        cv2.waitKey(1)

    while True:  # start by itself once the arm is really being moved with the board in view
        with lock:
            im = S['img'][WC]
        q = rows(a.arm, time.time() - 1.0)[1]
        mv = len(q) > 10 and np.degrees(np.ptp(q[:, :6], 0).max()) > 4 and q[-1][1] > 0.3
        n = 0
        if im is not None:
            _, i, _ = corn(im)
            n = 0 if i is None else len(i)
        show(
            im,
            'SLOWLY MOVE SIDE TO SIDE',
            (
                f'{a.arm} arm: keep the board in the picture. It starts by itself.'
                if n >= 30
                else f'{a.arm} arm: put the board in the picture first'
            ),
            (255, 255, 255),
        )
        if mv and n >= 30:
            break
        time.sleep(0.02)
    print('sweep started', time.strftime('%H:%M:%S'), flush=True)
    t0 = time.time()
    while time.time() - t0 < a.sweep:
        with lock:
            im, t = S['img'][WC], S['t'][WC]
        if im is not None and t != last:
            last = t
            c, i, _ = corn(im)
            F.append((t, None if i is None else np.c_[i, c]))
            show(
                im,
                f'KEEP MOVING SLOWLY  {max(0,a.sweep-time.time()+t0):.0f}',
                ('board seen' if i is not None and len(i) >= 30 else 'BOARD OUT OF VIEW: move back'),
                (0, 255, 0),
            )
        time.sleep(0.004)
    tj, pj, _ = rows(a.arm, t0 - 1)
    K, k = S['info'][WC]
    np.savez(
        OUT + f'sweep_{a.arm}.npz',
        tj=tj,
        qj=pj[:, :6],
        tf=np.array([f[0] for f in F if f[1] is not None]),
        n=np.array([len(f[1]) for f in F if f[1] is not None]),
        c=np.concatenate([f[1] for f in F if f[1] is not None]),
        K=K,
        k=k,
    )
    [
        show(im, 'DONE!  THANK YOU', 'you can lower both leaders or wait', (0, 255, 0)) or time.sleep(0.05)
        for _ in range(60)
    ]
    print('sweep saved:', len(F), 'pictures', len(tj), 'joint readings')
    alive[0] = False
    proc[0].kill()
    os._exit(0)


def auto_place():  # same board place and top camera as in earlier shots? otherwise a new place number (old shots stay valid for arm and camera mount)
    t0 = time.time()
    while len(hist[0]) < 5 and time.time() - t0 < 30:
        time.sleep(0.1)
    if len(hist[0]) < 5:
        return None, 'no top picture'
    said = 0
    while True:  # the top camera must see the whole board, so both arms have to be down first
        r = [rows(x, time.time() - 0.5)[1] for x in ('left', 'right')]
        if all(len(x) and x[-1][1] < 0.1 for x in r):
            time.sleep(1.0)
            break
        if not said:
            print('waiting for both arms to be down', flush=True)
            said = 1
        if not a.headless:
            v = np.zeros((H, W, 3), np.uint8)
            cv2.putText(v, 'LOWER BOTH LEADERS FIRST', (20, 300), 0, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
            cv2.putText(v, f'then the {a.arm} arm starts here', (20, 400), 0, 1.6, (200, 200, 200), 3, cv2.LINE_AA)
            cv2.imshow('hand-eye', v)
            cv2.waitKey(50)
        time.sleep(0.05)
    with lock:
        g = np.median(np.stack([x for _, x in hist[0]][-5:]), 0).astype(np.uint8)
        Kt, kt = S['info'][0]
    g = np.clip(g.astype(np.float32) * max(1, 200 / np.percentile(g, 99.5)), 0, 255).astype(np.uint8)
    N0 = START['top_T_board']
    B = [N0]
    P = {}
    st = []
    with lock:
        w = S['img'][WC]
    c, i, _ = corn(w) if w is not None else (None, None, None)
    q = rows(a.arm, time.time() - 1)[1]
    if (
        i is not None and len(i) >= 10 and len(q)
    ):  # rough place from the wrist picture, laid flat on the table, with small shifts around it
        W_ = (
            N0
            @ np.linalg.inv(START[a.arm + '_base_T_board'])
            @ he.fk(q[-1][:6])[0]
            @ he.CAD
            @ he.pnp(np.asarray(c), np.asarray(i), *S['info'][WC])
        )
        L = np.linalg.inv(N0) @ W_
        y = np.arctan2(L[1, 0], L[0, 0])
        cen = (L @ np.r_[0.14, 0.09, 0, 1])[:3]
        G = [(0, 0)] + sorted(
            ((dx, dy) for dx in np.arange(-0.06, 0.061, 0.01) for dy in np.arange(-0.06, 0.061, 0.01) if dx or dy),
            key=lambda d: d[0] ** 2 + d[1] ** 2,
        )
        for dx, dy in G:
            M = np.eye(4)
            M[:2, :2] = [[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]]
            M[:3, 3] = np.r_[cen[0] + dx, cen[1] + dy, 0] - M[:3, :3] @ np.r_[0.14, 0.09, 0]
            st.append(N0 @ M)
    T, _ = bl.top_pose(
        g,
        Kt,
        kt,
        [np.load(OUT + f)['T'] for f in sorted(os.listdir(OUT), reverse=True) if f.startswith('top_p')] + B[:1] + st,
    )
    for f in sorted(os.listdir(OUT)):
        if '_p' in f and f.endswith('.npz') and f.startswith(('left_', 'right_')):
            P.setdefault(int(f.split('_p')[1].split('_')[0]), []).append(f)
    if T is None:
        return max(P, default=0) + 1, 'top camera cannot find the board: counted as a new place'
    new = max(P, default=0) + 1
    for p in sorted(P, reverse=True):
        if os.path.exists(OUT + f'top_p{p}.npz'):
            U = np.load(OUT + f'top_p{p}.npz')['T']
        else:
            z = np.median(np.stack([np.load(OUT + f)['top'] for f in P[p][:7]]), 0).astype(np.uint8)
            U, _ = bl.top_pose(z, Kt, kt, [T] + B)
        if U is not None:
            d = 1000 * np.linalg.norm(((U - T) @ np.r_[0.14, 0.09, 0, 1])[:3])
            r = he.ang(U[:3, :3].T @ T[:3, :3])
            print(f'  against place {p}: board {d:.1f} mm, {r:.2f} deg away in the top camera', flush=True)
            if d < 1.5 and r < 0.4:
                return p, 'same place'
    np.savez(OUT + f'top_p{new}.npz', T=T, top=g)
    return new, 'new place'


while S['info'][WC] is None or S['info'][0] is None:
    time.sleep(0.1)
pl, why = auto_place()
print('board place', pl, why, flush=True)
PLACE = pl or 1
shots = sorted(f for f in os.listdir(OUT) if f.startswith(f'{a.arm}_p') and f.endswith('.npz'))
Z = [np.load(OUT + f) for f in shots]
taken = [z['Tcb'] for z in Z if int(z['place']) == PLACE]
ne = sum(int(z['target']) >= 100 for z in Z)
todo = list(range(100 + ne, 100 + a.shots))
print(f'{len(todo)} shots wanted', flush=True)
EZ['u'] = guide.Useful(
    a.arm,
    [
        dict(q=z['q'], c=z['c'].astype(float), i=z['i'], b=1)
        for z in Z
        if int(z['place']) == min(int(y['place']) for y in Z)
    ],
    *S['info'][WC],
)
for p in sorted({int(z['place']) for z in Z} | {PLACE})[
    1 if Z else 0 :
]:  # later places: board from their first shot, or from the top camera
    z = [z for z in Z if int(z['place']) == p]
    U = EZ['u']
    if z:
        U.new_board(np.linalg.inv(guide.pred(np.r_[U.x[:10], np.zeros(6), U.x[16:]], z[0]['q'][None])[0]) @ z[0]['Tcb'])
        [U.add(y['q'], y['Tcb']) for y in z]
    elif Z:
        EZ['fresh'] = True
print('expected worst error now mm, deg', EZ['u'].err(EZ['u'].A).round(2), flush=True)


def coach():
    last = 0
    U = EZ['u']
    while alive[0]:
        try:
            p = rows(a.arm, time.time() - 0.3)[1]
            if len(p):
                q = p[-1][:6]
                EZ['score'] = U.score(q)
                if time.time() - last > 2 or not EZ['hint']:
                    EZ['hint'] = U.hint(q, EZ['hint'])
                    last = time.time()
        except Exception as e:
            print('coach', repr(e), flush=True)
            time.sleep(1)
        time.sleep(0.05)


threading.Thread(target=coach, daemon=True).start()
shown = lastfn = still0 = None
vis = ('', (255, 255, 255), None, None)
T0 = None
said = ''
while todo and not (EZ['u'] and (EZ['u'].err(EZ['u'].A) <= [3.0, 0.5]).all() and len(taken) >= 24):
    pr = problem()
    if pr != said:
        print(time.strftime('%H:%M:%S'), ('PROBLEM: ' + pr) if pr else 'all signals fine', flush=True)
        said = pr
    with lock:
        im, t = S['img'][WC], S['t'][WC]
    if im is None:
        time.sleep(0.05)
        still0 = None
        continue
    msg, col = ('', (255, 255, 255))
    c = i = None
    if pr:
        still0 = None
        msg, col = pr, (0, 0, 255)
    elif t != lastfn:
        lastfn = t
        c, i, _ = corn(im)
        now = time.time()
        tj, pj, _ = rows(a.arm, now - 1.0)
        quiet = (
            len(tj) >= 20
            and tj[-1] - tj[0] > 0.7
            and np.ptp(pj[:, :6], 0).max() < np.radians(0.7)
            and np.abs(pj[: len(pj) // 2, :6].mean(0) - pj[len(pj) // 2 :, :6].mean(0)).max() < np.radians(0.1)
        )  # small tremble is averaged out, drift is not allowed
        if i is None or len(i) < 30:
            still0 = None
            msg = 'BOARD IN THE MIDDLE, PLEASE'
        else:
            T = he.pnp(c, i, *S['info'][WC])
            new = all(np.linalg.norm(T[:3, 3] - u[:3, 3]) > 0.035 or he.ang(T[:3, :3].T @ u[:3, :3]) > 7 for u in taken)
            if len(pj) and abs(pj[-1][1]) < 0.3:
                msg = 'lift both leaders to start'
                still0 = None
            elif not new:
                msg = EZ['hint']
                still0 = None
            elif EZ['score'] < 0.3 and not EZ.get('fresh'):
                msg = EZ['hint']
                still0 = None
            elif not quiet:
                msg = 'GOOD VIEW: HOLD STILL'
                col = (0, 255, 0)
                still0 = None
            else:
                T0 = T if still0 is None or T0 is None else T0
                still0 = still0 or now
                drift = 1000 * np.linalg.norm((T @ np.r_[0.14, 0.09, 0, 1] - T0 @ np.r_[0.14, 0.09, 0, 1])[:3])
                msg = 'holding...'
                if drift > 4 or he.ang(T[:3, :3].T @ T0[:3, :3]) > 0.9:
                    still0 = T0 = None
                    msg = 'picture still moving'
                    col = (0, 255, 255)
                if still0 and now - still0 > 0.5:
                    with lock:
                        st = np.stack([x for tt, x in hist[WC]][-8:])
                        tt = [tt for tt, x in hist[WC]][-8:]
                        tp = np.stack([x for _, x in hist[0]][-5:])
                    g = st[-1]
                    D = [corn(x)[:2] for x in st]
                    D = [dict(zip(i_.tolist(), c_)) for c_, i_ in D if i_ is not None]
                    ids = sorted(set.intersection(*[set(d) for d in D])) if len(D) >= 6 else []
                    i = np.array(ids, int) if len(ids) >= 30 else None
                    c = np.array([[d[j] for j in ids] for d in D]).mean(0) if i is not None else None
                    sel = (tj >= tt[0] - 0.02) & (tj <= tt[-1] + 0.02)
                    q = pj[sel if sel.sum() > 15 else slice(None)].mean(0)
                    ptop = np.median(tp, 0).astype(np.uint8)
                    if i is not None and len(i) >= 30:
                        K, k = S['info'][WC]
                        Kt, kt = S['info'][0]
                        T = he.pnp(c, i, K, k)
                        n = len(taken)
                        f = f'{a.arm}_p{PLACE}_{n:02d}.npz'
                        while os.path.exists(OUT + f):
                            n += 1
                            f = f'{a.arm}_p{PLACE}_{n:02d}.npz'
                        target = todo[0]
                        np.savez_compressed(
                            OUT + f,
                            q=q[:6],
                            grip=q[6:],
                            c=c,
                            i=i,
                            K=K,
                            k=k,
                            Kt=Kt,
                            kt=kt,
                            wrist=g,
                            top=ptop,
                            Tcb=T,
                            t=tt[-1],
                            tj=tj,
                            pj=pj,
                            target=target,
                            arm=a.arm,
                            place=PLACE,
                        )
                        taken.append(T)
                        todo.pop(0)
                        flash = now
                        still0 = None
                        print(
                            f'\a shot {len(taken)}: {len(i)} corners, joint spread {np.degrees(np.ptp(pj[:,:6],0).max()):.3f} deg, {len(todo)} left',
                            flush=True,
                        )
                        if EZ.pop('fresh', False):
                            U = EZ['u']
                            U.new_board(
                                np.linalg.inv(guide.pred(np.r_[U.x[:10], np.zeros(6), U.x[16:]], q[None, :6])[0]) @ T
                            )
                        EZ['u'].add(q[:6])
                        EZ['hint'] = ''
                        EZ['score'] = 0.0
                        print('   expected worst error mm, deg', EZ['u'].err(EZ['u'].A).round(2), flush=True)
    if pr or t != shown:
        vis = (msg, col, c, i)
        shown = t
    msg, col, c, i = vis
    if not a.headless:
        v = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if i is not None and len(i) >= 16:
            oo = he.proj(he.pnp(c, i, *S['info'][WC]), Q, *S['info'][WC]).astype(int)
            cv2.polylines(v, [oo], True, (255, 160, 0), 2)
            cv2.circle(v, tuple(int(x) for x in oo[0]), 9, (255, 160, 0), -1)
        got = time.time() - flash < 1.6
        big = f'GOT IT!  {len(todo)} LEFT' if got else ('HOLD STILL...' if msg == 'holding...' else msg.upper())
        cc = (0, 255, 0) if got or msg == 'holding...' else col
        fs = min(2.6, 2.6 * 1240 / max(1, cv2.getTextSize(big, 0, 2.6, 6)[0][0]))
        cv2.rectangle(v, (0, 0), (W, 170), (0, 0, 0), -1)
        cv2.putText(v, big, (20, 85), 0, fs, cc, 6, cv2.LINE_AA)
        sc = 0 if got or i is None or len(i) < 30 else EZ['score']
        cv2.rectangle(v, (20, 115), (900, 155), (90, 90, 90), 2)
        cv2.rectangle(v, (22, 117), (22 + int(876 * min(1, sc)), 153), (0, 200, 0) if sc >= 0.3 else (0, 170, 255), -1)
        cv2.line(v, (20 + int(880 * 0.3), 108), (20 + int(880 * 0.3), 162), (255, 255, 255), 3)
        cv2.putText(v, f'{len(todo)} LEFT', (930, 155), 0, 1.7, (255, 255, 255), 4, cv2.LINE_AA)
        if 'CLOCKWISE' in big:  # turning sign, as seen from above
            ccw = 'COUNTER' in big
            cx, cy = W - 170, H - 170
            cv2.ellipse(v, (cx, cy), (105, 105), 0, -60, 200, (0, 255, 255), 16, cv2.LINE_AA)
            e = np.radians(-60 if ccw else 200)
            p = np.array([cx + 105 * np.cos(e), cy + 105 * np.sin(e)])
            tn = np.array([-np.sin(e), np.cos(e)]) * (-1 if ccw else 1)
            nn = np.array([np.cos(e), np.sin(e)])
            cv2.fillPoly(v, [np.array([p + tn * 55, p + nn * 38, p - nn * 38]).astype(int)], (0, 255, 255))
            cv2.putText(v, 'from above', (cx - 95, cy + 155), 0, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        if time.time() - flash < 0.4:
            cv2.rectangle(v, (0, 54), (W - 1, H - 1), (255, 255, 255), 18)
        cv2.imshow('hand-eye', v)
        key = cv2.waitKey(8) & 255
        if key == ord('q'):
            break
        if key == ord('u') and taken:
            f = sorted(x for x in os.listdir(OUT) if x.startswith(f'{a.arm}_p{PLACE}_') and x.endswith('.npz'))[-1]
            tr = int(np.load(OUT + f)['target'])
            print('u: dropped', f, flush=True)
            os.rename(OUT + f, OUT + 'dropped_' + f + '_' + str(int(time.time())))
            taken.pop()
            todo.append(tr)
    else:
        time.sleep(0.003)
if not a.headless:  # say clearly that this is the normal end
    for _ in range(160):
        with lock:
            im = S['img'][WC]
        v = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(v, (0, 0), (W, 230), (0, 110, 0), -1)
        cv2.putText(v, f'{a.arm.upper()} ARM FINISHED!', (20, 95), 0, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.putText(
            v,
            f'{len(taken)} shots saved. This window closes by itself.',
            (20, 180),
            0,
            1.4,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.imshow('hand-eye', v)
        cv2.waitKey(50)
print('finished:', len(taken), 'shots,', len(todo), 'not needed')
alive[0] = False
proc[0].kill()
os._exit(0)
