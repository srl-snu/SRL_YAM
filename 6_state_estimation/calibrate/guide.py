"""How much would the current arm pose add to the calibration, and one simple motion to suggest (linear covariance)."""

import json
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from robot_model import LIMITS
from handeye import *

D = np.pi / 180
IDP = [0, 12, 91, 103, 45, 58]
SJ = 0.2
LO, HI = LIMITS.T
SG = np.r_[np.full(4, 8 * D), np.full(18, 0.002), np.full(18, 0.5 * D), 1e-8, 1e-8]
VIEWS = json.load(open(config.HERE + 'calibrate/view_poses.json'))  # for our table: board ~35 cm in front of an arm
CTR = {a: np.radians(VIEWS[a]['middle_deg']) for a in ('left', 'right')}


def pred(x, Q):
    q = np.array(Q, float).copy()
    q[:, 1:5] += x[6:10]
    F = fk(q, x[16:34].reshape(6, 3), np.stack([Ro.from_rotvec(v).as_matrix() for v in x[34:52].reshape(6, 3)]))
    return inv(F @ v2T(x[:6])) @ v2T(x[10:16])


def fit(S, K, k, x0):
    Q = np.array([s['q'] for s in S])

    def f(x):
        T = pred(x, Q)
        return np.concatenate(
            [((proj(t, OBJ[s['i']], K, k) - s['c']) / 0.3 / np.sqrt(len(s['i']) / 60)).ravel() for t, s in zip(T, S)]
            + [x[6:10] / SG[:4], x[16:54] / SG[4:]]
        )

    return least_squares(f, x0, loss='soft_l1', f_scale=3.0, x_scale='jac', max_nfev=40).x


class Useful:
    def __init__(s, arm, S, K, k):
        s.arm, s.K, s.k = arm, K, k
        s.lock = threading.Lock()
        if len(S) >= 8:
            r = solve(S, K, k, sig_off=8 * D)
            s.x = fit(S, K, k, np.r_[r['x'][:16], np.zeros(38)])
        else:
            B = np.array(config.setup()['board_start'][arm + '_base_T_board'])
            s.x = np.r_[T2v(CAD), 0, 0, 0, 0, T2v(B), np.zeros(38)]
        P = [np.array(q) for q in VIEWS[arm]['poses_rad']]
        s.Gq = P + [t['q'] for t in S]
        A = np.zeros((54, 54))
        j = np.r_[6:10, 16:54]
        A[j, j] = 1 / SG**2
        A[np.r_[:6, 10:16], np.r_[:6, 10:16]] += 1e-3
        s.A = A + sum((s.info(t['q']) for t in S), np.zeros((54, 54)))
        s.refresh()

    def new_board(
        s, B
    ):  # the board stands somewhere else: forget the old board pose, keep what is known about the arm and camera
        with s.lock:
            a = np.r_[:10, 16:54]
            b = np.r_[10:16]
            M = s.A
            m = M[np.ix_(a, a)] - M[np.ix_(a, b)] @ inv(M[np.ix_(b, b)]) @ M[np.ix_(b, a)]
            A = np.zeros((54, 54))
            A[np.ix_(a, a)] = m
            A[b, b] = 1e-3
            s.A = A
            s.x = s.x.copy()
            s.x[10:16] = T2v(B)
            s.refresh()

    def refresh(s):
        g = np.random.default_rng(0)
        s.G = [s.JP(q) for q in s.Gq]
        s.C = []
        n = 0
        while len(s.C) < 60 and n < 6000:
            n += 1
            q = CTR[s.arm] + np.radians(g.uniform(-1, 1, 6) * [15, 14, 20, 20, 15, 30])
            if s.ok(q):
                s.C.append(s.info(q))
        if len(s.C) < 10:
            print('few comfortable views of the board from here:', len(s.C), flush=True)
        s.rank()

    def JP(s, q):
        f = lambda x: inv(pred(x, q[None])[0])
        o = []
        for v in np.eye(54):
            a, b = f(s.x + 1e-6 * v), f(s.x - 1e-6 * v)
            o.append(
                np.r_[
                    (a[:3, 3] - b[:3, 3]) * 1000 / 2e-6,
                    Ro.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec(degrees=True) / 2e-6,
                ]
            )
        return np.array(o).T

    def info(s, q):
        f = lambda x, q: proj(pred(x, q[None])[0], OBJ[IDP], s.K, s.k).ravel()
        e = 1e-6
        J = np.array([(f(s.x + e * v, q) - f(s.x - e * v, q)) / 2 / e for v in np.eye(54)]).T
        G = np.array([(f(s.x, q + e * v) - f(s.x, q - e * v)) / 2 / e for v in np.eye(6)]).T
        return J.T @ inv(G @ G.T * (SJ * D) ** 2 + np.eye(12) * 0.09) @ J

    def err(s, A):
        C = inv(A)
        v = np.array(
            [np.r_[np.sqrt(np.trace((J @ C @ J.T)[:3, :3])), np.sqrt(np.trace((J @ C @ J.T)[3:, 3:]))] for J in s.G]
        )
        return v.max(0)

    def cost(s, A):
        C = inv(A)
        v = np.array(
            [np.r_[np.sqrt(np.trace((J @ C @ J.T)[:3, :3])), np.sqrt(np.trace((J @ C @ J.T)[3:, 3:]))] for J in s.G]
        )
        return (v.mean(0) + v.max(0)) @ [1 / 3, 2]

    def ok(s, q):
        T = pred(s.x, q[None])[0]
        uv = proj(T, OBJ, s.K, s.k)
        z = (OBJ @ T[:3, :3].T + T[:3, 3])[:, 2]
        n = ((z > 0.07) & (uv[:, 0] > 15) & (uv[:, 0] < 1265) & (uv[:, 1] > 15) & (uv[:, 1] < 700)).sum()
        c = inv(T)
        d = np.linalg.norm((T @ np.r_[0.14, 0.09, 0, 1])[:3])
        return n >= 60 and 0.19 < d < 0.46 and abs(c[2, 3]) > 0.16 and (q - LO).min() > 0.17 and (HI - q).min() > 0.17

    def rank(s):
        s.c0 = s.cost(s.A)
        s.g = np.sort([s.c0 - s.cost(s.A + i) for i in s.C])

    def add(s, q, T=None):
        with s.lock:
            s.A = s.A + s.info(q)
            s.rank()

    def score(s, q):
        return float(
            np.searchsorted(s.g, s.c0 - s.cost(s.A + s.info(q))) / len(s.g)
        )  # 0..1: rank among comfortable poses

    def moves(s, q):
        F = fk(q)[0]
        e = 1e-5
        J = np.array(
            [
                np.r_[(b := fk(q + e * v)[0])[:3, 3] - F[:3, 3], Ro.from_matrix(b[:3, :3] @ F[:3, :3].T).as_rotvec()]
                / e
                for v in np.eye(6)
            ]
        ).T
        Ji = J.T @ inv(J @ J.T + 1e-4 * np.eye(6))
        far = 1 if s.arm == 'left' else -1
        m = {}
        for nm, d in dict(RAISE=(0, 0, 0.06), LOWER=(0, 0, -0.05)).items():
            m[nm] = Ji @ np.r_[d, 0, 0, 0]
        m['MOVE AWAY FROM OTHER ARM'] = Ji @ np.r_[0, 0.05 * far, 0, 0, 0, 0]
        m['MOVE TOWARD OTHER ARM'] = Ji @ np.r_[0, -0.05 * far, 0, 0, 0, 0]
        w = (
            lambda a, x: Ji @ np.r_[0, 0, 0, np.array(a) * x * D]
        )  # turn the hand about a world axis, hand stays in place
        m['TWIST CLOCKWISE'] = w((0, 0, -1), 20)
        m['TWIST COUNTER-CLOCKWISE'] = w((0, 0, 1), 20)
        m['FINGERS OUT, AWAY FROM ROBOT'] = w((0, -1, 0), 12)
        m['FINGERS IN, TOWARD ROBOT'] = w((0, 1, 0), 12)
        m['FINGERS AWAY FROM OTHER ARM'] = w((far, 0, 0), 12)
        m['FINGERS TOWARD OTHER ARM'] = w((-far, 0, 0), 12)
        return m

    def hint(s, q, prev=None):
        c = CTR[s.arm]
        r = []
        for n, d in s.moves(q).items():
            p = q + d
            if not s.ok(p):
                continue
            over = np.maximum(
                0, np.abs(p - c) - np.radians([20, 22, 28, 28, 20, 40])
            ).sum()  # stay near the comfortable middle
            r.append((s.score(p) - 2 * over + (0.15 if n == prev else 0), n))
        return max(r)[1] if r else 'MOVE BACK OVER THE BOARD'
