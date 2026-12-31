"""solve.py SESSION [--dry]: hand-eye result from the shots of capture.py, for any number of board places.

Arm model: kinematics of the YAM + joint offsets + small link corrections. Every shot is also predicted once by a fit that did
not use it (the printed errors). Writes a NEW dated file into the session folder only (nothing with --dry).
"""

import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ == '__main__' and (len(sys.argv) < 2 or sys.argv[1].startswith('-')):
    sys.exit(__doc__)
import board as bl
import config
from handeye import *

D = np.pi / 180
CEN = np.array([0.14, 0.09, 0, 1])
SO, SL, SR = 10 * D, 0.002, 0.5 * D


def free(x, q):
    q = np.atleast_2d(q).copy()
    q[:, 1:5] += x[6:10]
    return fk(q, x[10:28].reshape(6, 3), np.stack([Ro.from_rotvec(v).as_matrix() for v in x[28:46].reshape(6, 3)]))


def fit(a):
    S, idx, x0, K, k, pl = a
    Q = np.array([S[j]['q'] for j in idx])
    sg = np.r_[np.full(4, SO), np.full(18, SL), np.full(18, SR)]

    def f(x):
        T = inv(free(x, Q) @ v2T(x[:6]))
        return np.concatenate(
            [
                (
                    (proj(T[n] @ v2T(x[46 + 6 * pl.index(S[j]['b']) :][:6]), OBJ[S[j]['i']], K, k) - S[j]['c'])
                    / 0.3
                    / np.sqrt(len(S[j]['i']) / 60)
                ).ravel()
                for n, j in enumerate(idx)
            ]
            + [x[6:46] / sg]
        )

    x = x0
    for fs in (30.0, 3.0):
        x = least_squares(f, x, loss='soft_l1', f_scale=fs, x_scale='jac', max_nfev=40).x
    return x


med = lambda x, s, K, k, pl: np.median(
    np.linalg.norm(
        proj(inv(free(x, s['q'])[0] @ v2T(x[:6])) @ v2T(x[46 + 6 * pl.index(s['b']) :][:6]), OBJ[s['i']], K, k)
        - s['c'],
        axis=1,
    )
)
if __name__ == '__main__':
    ses = sys.argv[1]
    dry = '--dry' in sys.argv
    d = config.WORK + f'calibration/sessions/{ses}/'
    RES = {}
    pool = Pool(min(12, os.cpu_count()))
    TOP = {}
    W = {}
    Zs = {a: [dict(np.load(f)) for f in sorted(glob.glob(d + f'{a}_p*_*.npz'))] for a in ('left', 'right')}
    B0 = [np.array(config.setup()['board_start']['top_T_board'])]
    for p in sorted(
        {int(z['place']) for v in Zs.values() for z in v}
    ):  # top camera, one board pose per place; refuse shots during which it moved
        V = sorted([z for v in Zs.values() for z in v if int(z['place']) == p], key=lambda z: float(z['t']))
        g = np.median([z['top'] for z in V[:7]], 0).astype(np.uint8)
        f = d + f'top_p{p}.npz'
        T = np.load(f)['T'] if os.path.exists(f) else bl.top_pose(g, V[0]['Kt'], V[0]['kt'], B0)[0]
        for z in V:
            z['moved'] = 0.0
        if T is None:
            print(f'place {p}: top camera could not find the board')
            continue
        TOP[p] = T
        c = proj(T, OBJ, V[0]['Kt'], V[0]['kt'])
        x0, y0 = c.min(0).astype(int)
        w, h = ((c.max(0) - c.min(0)) // 2 * 2).astype(int)
        cut = lambda g: g[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        hw = cv2.createHanningWindow((int(w), int(h)), cv2.CV_32F)
        z0 = np.array(cv2.phaseCorrelate(cut(g), cut(g), hw)[0])
        for z in V:
            m, r = cv2.phaseCorrelate(cut(g), cut(z['top']), hw)
            z['moved'] = float(np.linalg.norm(np.array(m) - z0)) if r > 0.6 else 0.0
        print(f'place {p}: {len(V)} shots, most movement seen by the top camera {max(z["moved"] for z in V):.2f} px')
    for arm, Z in Zs.items():
        Z = [z for z in Z if z['moved'] <= 0.4]
        if len(Z) < 10:
            print(arm, len(Z), 'usable shots: too few')
            continue
        K, k = Z[0]['K'], Z[0]['k']
        S = [dict(q=z['q'], c=z['c'].astype(float), i=z['i'], b=int(z['place'])) for z in Z]
        pl = sorted({s['b'] for s in S})
        r = robust(S, K, k, sig_off=SO)
        x = np.r_[r['x'][:10], np.zeros(36), r['x'][10:]]
        idx = [j for j in range(len(S)) if r['med'][j] < 30]
        for _ in range(3):  # throw out shots that do not fit, one round at a time
            x = fit((S, idx, x, K, k, pl))
            e = np.array([med(x, S[j], K, k, pl) for j in range(len(S))])
            n = [j for j in idx if e[j] < max(2.5, 5 * np.median(e[idx]))]
            if n == idx or len(n) < 10:
                break
            idx = n
        L = pool.map(fit, [(S, [i for i in idx if i != j], x, K, k, pl) for j in idx])
        E = []
        for l, j in zip(L, idx):
            if sum(S[i]['b'] == S[j]['b'] for i in idx) < 3:
                continue
            A = free(l, S[j]['q'])[0] @ v2T(l[:6])
            B = v2T(l[46 + 6 * pl.index(S[j]['b']) :][:6]) @ inv(r['Tcb'][j])
            E.append((1000 * np.linalg.norm(A[:3, 3] - B[:3, 3]), ang(A[:3, :3].T @ B[:3, :3])))
        E = np.array(E)
        X = v2T(x[:6])
        print(
            f"\n{arm}: {len(idx)} shots used, {len(S)-len(idx)} thrown out {[j for j in range(len(S)) if j not in idx]}, places {pl}, misfit {np.median(e[idx]):.2f} px (worst {e[idx].max():.2f})\n  joint offsets j2..j5 deg {(x[6:10]/D).round(2)}; mount vs drawing {1000*np.linalg.norm(X[:3,3]-CAD[:3,3]):.1f} mm {ang(X[:3,:3].T@CAD[:3,:3]):.1f} deg\n  each shot predicted from the others: median {np.median(E[:,0]):.1f} mm {np.median(E[:,1]):.2f} deg, 90% {np.percentile(E[:,0],90):.1f} mm {np.percentile(E[:,1],90):.2f} deg, worst {E[:,0].max():.1f} mm {E[:,1].max():.2f} deg"
        )
        ps = [p for p in pl if p in TOP]
        Bp = {p: v2T(x[46 + 6 * pl.index(p) :][:6]) for p in pl}
        RES[arm] = dict(
            gripper_T_camera=X.tolist(),
            joint_offset_rad=np.r_[0, x[6:10], 0].tolist(),
            link_dP_m=x[10:28].reshape(6, 3).tolist(),
            link_dR_rotvec=x[28:46].reshape(6, 3).tolist(),
            base_T_board={str(p): Bp[p].tolist() for p in pl},
            shots=len(idx),
            left_out_mm_deg=E.tolist(),
        )
        if ps:
            M = [Bp[p] @ inv(TOP[p]) for p in ps]
            near = [
                m
                for m in M
                if ang(m[:3, :3].T @ M[-1][:3, :3]) < 1
                and 1000 * np.linalg.norm(((m - M[-1]) @ TOP[ps[-1]] @ CEN)[:3]) < 5
            ]
            c0 = np.mean([(TOP[p] @ CEN)[:3] for p in ps], 0)
            Tm = np.eye(4)
            Tm[:3, :3] = Ro.from_matrix([m[:3, :3] for m in near]).mean().as_matrix()
            Tm[:3, 3] = np.mean([(m @ np.r_[c0, 1])[:3] for m in near], 0) - Tm[:3, :3] @ c0
            RES[arm]['base_T_top'] = Tm.tolist()
            print('  base_T_top: mean of', len(near), 'board places')
            W[arm] = {p: Bp[p] @ inv(TOP[p]) for p in ps}
        for a, b in zip(ps, ps[1:]):
            A = W[arm][a] @ TOP[b]
            B = Bp[b]
            print(
                f'  top camera pose from place {a} and from place {b} differ by {1000*np.linalg.norm(((A-B)@CEN)[:3]):.1f} mm {ang(A[:3,:3].T@B[:3,:3]):.2f} deg (also large if the top camera was moved between visits)'
            )
        f = d + f'sweep_{arm}.npz'
        if os.path.exists(f):
            z = np.load(f)
            o = np.r_[0, np.cumsum(z['n'])]
            u = np.r_[True, np.diff(z['tj']) > 0]
            tj, qj = z['tj'][u], z['qj'][u]

            def cost(lag, Bs=None):
                Bs = BS if Bs is None else Bs
                v = []
                for n, t in enumerate(z['tf']):
                    c = z['c'][o[n] : o[n + 1]]
                    if tj[0] < t + lag < tj[-1] and len(c) >= 30:
                        q = np.array([np.interp(t + lag, tj, qj[:, m]) for m in range(6)])
                        v.append(
                            np.median(
                                np.linalg.norm(
                                    proj(inv(free(x, q)[0] @ X) @ Bs, OBJ[c[:, 0].astype(int)], K, k) - c[:, 1:], axis=1
                                )
                            )
                        )
                return np.median(v) if v else 1e9

            BS = min(Bp.values(), key=lambda b: cost(0.0, b))  # the place where the sweep was filmed
            g1 = np.arange(-0.15, 0.151, 0.01)
            b = g1[np.argmin([cost(t) for t in g1])]
            g2 = np.arange(b - 0.01, b + 0.0101, 0.001)
            c2 = [cost(t) for t in g2]
            RES[arm]['joint_time_minus_picture_time_s'] = float(g2[np.argmin(c2)])
            print(f'  time offset {1000*g2[np.argmin(c2)]:.0f} ms, misfit while moving {min(c2):.2f} px')
    if len(W) == 2:
        A, B = W['left'], W['right']
        c = [p for p in A if p in B]
        if len(c) > 1:
            M = [A[p] @ inv(B[p]) for p in c]
            print(
                f'\nright base from left base, place {c[0]} against place {c[-1]}: {1000*np.linalg.norm((M[0]-M[-1])[:3,3]):.1f} mm, {ang(M[0][:3,:3].T@M[-1][:3,:3]):.2f} deg apart'
            )
    if not dry and RES:
        f = d + time.strftime('handeye_%Y%m%d_%H%M%S.json')
        json.dump(
            dict(
                date=time.strftime('%F %T %z'),
                session=ses,
                note='4x4 poses in metres. FK: solve.free() with offsets and link corrections, then gripper_T_camera. Valid until a camera, mount or base moves',
                **RES,
            ),
            open(f, 'x'),
            indent=1,
        )
        print('\nwrote', f, '\nput this name into "handeye" of setup.json to use it')
