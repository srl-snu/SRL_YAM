"""Hand-eye solver: arm kinematics in numpy + fit of all board-corner pixels.

Unknowns per arm: gripper_T_camera (6), base_T_board (6 per board place), joint offsets j2..j5 (weak prior). Offsets of j1 and
j6 cannot be observed (they merge into the base and the camera mount). OBJ: the 104 inner corners of the board, 20 mm apart.
"""

import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot_model import AX, CAD, P, R0


def fk(q, dP=0, dR=None):
    q = np.atleast_2d(q)
    T = np.tile(np.eye(4), (len(q), 1, 1))
    p = P + dP
    r = R0 if dR is None else R0 @ dR
    for i in range(6):
        a = q[:, i] * AX[i]
        c, s, z, o = np.cos(a), np.sin(a), 0 * a, 0 * a + 1
        Rz = np.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(-1, 3, 3)
        T[:, :3, 3] = T[:, :3, 3] + T[:, :3, :3] @ p[i]
        T[:, :3, :3] = T[:, :3, :3] @ r[i] @ Rz
    return T


v2T = lambda v: (
    lambda T: (
        T.__setitem__((slice(3), slice(3)), Ro.from_rotvec(v[:3]).as_matrix()),
        T.__setitem__((slice(3), 3), v[3:]),
        T,
    )[2]
)(np.eye(4))
T2v = lambda T: np.r_[Ro.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
inv = np.linalg.inv
ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
OBJ = np.array([[(i + 1) * 0.02, (j + 1) * 0.02, 0] for j in range(8) for i in range(13)])


def proj(T, X, K, k):
    Y = X @ T[:3, :3].T + T[:3, 3]
    x = Y[:, :2] / Y[:, 2:]
    r = (x**2).sum(1)
    f = 1 + k[0] * r + k[1] * r**2 + k[4] * r**3
    a, b = x.T
    return np.c_[
        (a * f + 2 * k[2] * a * b + k[3] * (r + 2 * a * a)) * K[0, 0] + K[0, 2],
        (b * f + 2 * k[3] * a * b + k[2] * (r + 2 * b * b)) * K[1, 1] + K[1, 2],
    ]


def pnp(c, i, K, k):
    x = cv2.undistortPoints(c.reshape(-1, 1, 2).astype(np.float64), K, k)
    r = cv2.solvePnPGeneric(OBJ[i], x, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    Ts = []
    for a, b in zip(r[1], r[2]):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(a)[0]
        T[:3, 3] = b.ravel()
        Ts.append(T)
    T = min(Ts, key=lambda T: np.square(proj(T, OBJ[i], K, k) - c).sum())
    a, b = cv2.solvePnPRefineLM(
        OBJ[i], c.astype(np.float64), K, k, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()
    )
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(a)[0]
    T[:3, 3] = b.ravel()
    return T


def solve(S, K, k, sig_off=np.radians(1.0), px=0.3, offsets=True, keep=None, x0=None):
    """S: list of dict(q=6, c=Nx2 px, i=ids, b=board place id). returns dict"""
    keep = np.ones(len(S), bool) if keep is None else keep
    bs = sorted({s['b'] for s in S})
    nb = len(bs)
    Tcb = [pnp(s['c'], s['i'], K, k) for s in S]
    Q = np.array([s['q'] for s in S])
    if x0 is None:  # start: textbook hand-eye (Park) on the poses; CAD mount as a second start
        F = fk(Q)
        best = None
        ks = np.where(keep)[0]
        starts = [CAD]
        g = [j for j in ks if S[j]['b'] == S[ks[0]]['b']]
        try:
            R, t = cv2.calibrateHandEye(
                [F[j][:3, :3] for j in g],
                [F[j][:3, 3] for j in g],
                [Tcb[j][:3, :3] for j in g],
                [Tcb[j][:3, 3] for j in g],
                method=cv2.CALIB_HAND_EYE_PARK,
            )
            X = np.eye(4)
            X[:3, :3] = R
            X[:3, 3] = t.ravel()
            starts += [X] if np.isfinite(X).all() and np.linalg.det(R) > 0.9 and np.linalg.norm(t) < 0.5 else []
        except cv2.error:
            pass
        cand = []
        for X in starts:
            v = [T2v(X), np.zeros(4)]
            for b in bs:
                E = [F[j] @ X @ Tcb[j] for j in ks if S[j]['b'] == b] or [np.eye(4)]
                m = np.argmin(
                    [
                        sum(
                            np.linalg.norm(a[:3, 3] - e[:3, 3]) + 0.2 * np.radians(ang(a[:3, :3].T @ e[:3, :3]))
                            for e in E
                        )
                        for a in E
                    ]
                )
                v.append(T2v(E[m]))
            cand.append(np.concatenate(v))
    else:
        cand = [x0]

    def f(x, all_=False):
        q = Q.copy()
        q[:, 1:5] += x[6:10] if offsets else 0
        F = fk(q)
        X = v2T(x[:6])
        o = []
        for j, s in enumerate(S):
            if keep[j] or all_:
                o.append(
                    (
                        proj(
                            inv(F[j] @ X) @ v2T(x[10 + 6 * bs.index(s['b']) : 16 + 6 * bs.index(s['b'])]),
                            OBJ[s['i']],
                            K,
                            k,
                        )
                        - s['c']
                    )
                    / px
                    / np.sqrt(len(s['i']) / 60)
                )
        return o if all_ else np.concatenate([a.ravel() for a in o] + [x[6:10] / sig_off])

    best = None
    for x in cand:
        for fs in (30, 3.0) if x0 is None else (3.0,):
            r = least_squares(f, x, loss='soft_l1', f_scale=fs, x_scale='jac', max_nfev=60)
            x = r.x
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    e = np.array([np.median(np.linalg.norm(a * px * np.sqrt(len(s['i']) / 60), axis=1)) for a, s in zip(f(x, True), S)])
    J = best.jac
    cov = None
    try:
        cov = inv(J.T @ J)
    except np.linalg.LinAlgError:
        pass
    return dict(
        x=x,
        X=v2T(x[:6]),
        off=x[6:10],
        B={b: v2T(x[10 + 6 * n : 16 + 6 * n]) for n, b in enumerate(bs)},
        med=e,
        keep=keep,
        cov=cov,
        Tcb=Tcb,
    )


def robust(S, K, k, **a):
    """solve, throw out shots that disagree with the rest (board bumped, frozen joint reading, bad detection), solve again"""
    keep = np.ones(len(S), bool)
    r = solve(S, K, k, keep=keep, **a)
    for _ in range(6):
        m = np.median(r['med'][keep])
        lim = max(1.5, 4 * m)
        nk = r['med'] < lim
        # drop the worst few at a time so one bad shot cannot take good ones with it
        bad = [j for j in np.argsort(-r['med']) if keep[j] and not nk[j]][:2]
        if not bad or keep.sum() - len(bad) < 8:
            break
        keep = keep.copy()
        keep[bad] = False
        r = solve(S, K, k, keep=keep, **a)
        back = (~keep) & (r['med'] < max(1.5, 3 * np.median(r['med'][keep])))
        if back.any():
            keep = keep | back
            r = solve(S, K, k, keep=keep, **a)
    return r
