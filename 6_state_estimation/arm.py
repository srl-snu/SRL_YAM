"""Where the wrist cameras and grippers are, from joint readings + hand-eye result, at the time each picture was taken;
and the robot surface, so that its dark parts are not taken for object parts."""

import json

import numpy as np
from scipy.spatial.transform import Rotation as Ro

import robot_model
from config import handeye_file

SIDE = {'w0': 'left', 'w1': 'right'}
inv = np.linalg.inv


class Arms:
    """q logs: {side: (t, pos[n,7])} in the cameras' clock. All results in the top-camera frame."""

    def __init__(s, log=None, res=None, max_gap=0.06, lag=None):
        r = json.load(open(res or handeye_file()))
        s.r = {}
        s.max_gap = max_gap
        s.log = {}
        for a in ('left', 'right'):
            v = r[a]
            s.r[a] = dict(
                X=np.array(v['gripper_T_camera']),
                off=np.array(v['joint_offset_rad']),
                dP=np.array(v['link_dP_m']),
                dR=np.stack([Ro.from_rotvec(x).as_matrix() for x in v['link_dR_rotvec']]),
                TB=inv(np.array(v['base_T_top'])),
                BT=np.array(v['base_T_top']),
                lag=(lag or {}).get(a, v.get('joint_time_minus_picture_time_s', 0.0)),
            )
        if log:
            for a, (t, p) in log.items():
                t, p = np.asarray(t, float), np.asarray(p, float)
                k = np.r_[True, np.diff(t) > 0]
                s.log[a] = (t[k], p[k])

    def add(s, a, t, p, keep=400):  # live use
        T, P = s.log.get(a, (np.zeros(0), np.zeros((0, 7))))
        if len(T) == 0 or t > T[-1]:
            s.log[a] = (np.r_[T, t][-keep:], np.vstack([P, p])[-keep:])

    def q(s, a, t, lagged=True):
        """joint reading for a picture stamped t; None when the readings around it are missing"""
        T, P = s.log[a]
        t = t + (s.r[a]['lag'] if lagged else 0.0)
        k = int(np.searchsorted(T, t))
        if k == 0 or len(T) < 2:
            return None
        if k == len(T):
            return P[-1] + (P[-1] - P[-2]) / (T[-1] - T[-2]) * (t - T[-1]) if t - T[-1] < 0.015 else None
        if T[k] - T[k - 1] > s.max_gap:
            return None
        u = (t - T[k - 1]) / (T[k] - T[k - 1])
        return P[k - 1] + u * (P[k] - P[k - 1])

    def links(s, a, q):
        """pose of every link after its joint, base frame (7: base,link1..5,gripper)"""
        r = s.r[a]
        q = np.asarray(q[:6]) + r['off']
        T = np.eye(4)
        o = [T.copy()]
        for i in range(6):
            c, n = np.cos(q[i] * robot_model.AX[i]), np.sin(q[i] * robot_model.AX[i])
            T[:3, 3] = T[:3, 3] + T[:3, :3] @ (robot_model.P[i] + r['dP'][i])
            T[:3, :3] = T[:3, :3] @ robot_model.R0[i] @ r['dR'][i] @ np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]])
            o.append(T.copy())
        return o

    def grip(s, a, q):
        return s.r[a]['TB'] @ s.links(a, q)[-1]  # gripper in the top frame

    def cam(s, name, t):
        a = SIDE[name]
        q = s.q(a, t)
        return None if q is None else s.grip(a, q) @ s.r[a]['X']

    def base(s, a, X):
        return s.r[a]['BT'] @ X  # top frame -> this arm's base frame


class Robot:
    """robot surface for drawing: vertices V, triangles F, link B of every vertex; box = wrist camera housing"""

    def __init__(s, arms):
        z = robot_model.Z
        s.a = arms
        s.V, s.F, s.B = z['V'], z['F'].astype(np.int32), z['B']
        s.tp, s.tR, s.ta = z['tp'], [Ro.from_quat(q[[1, 2, 3, 0]]).as_matrix() for q in z['tq']], z['ta']
        bx = np.array([[x, y, z_] for x in (-0.022, 0.022) for y in (-0.022, 0.022) for z_ in (-0.024, 0.004)])
        s.box = bx
        f = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ],
            np.int32,
        )
        s.F = np.concatenate([s.F, f + len(s.V)])
