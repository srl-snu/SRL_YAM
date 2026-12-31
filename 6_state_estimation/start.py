"""First poses of all parts from one top-camera picture, with FoundationPose (not included, used unmodified)."""

import logging
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from config import FOUNDATIONPOSE, START_AREA, WORK

sys.path.insert(0, FOUNDATIONPOSE)
import nvdiffrast.torch as dr
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, nvdiffrast_render

import object_shape
from object_shape import mesh, names, part_mesh

logging.getLogger().setLevel(logging.WARNING)
logging.disable(logging.INFO)
AXIS = np.array([0, 1, 0.0])  # symmetry axis of every lamp part, in the mesh frame
SYM = dict(base=4, bulb=36, hood=36)  # base: 90 deg steps. bulb/hood: treated as fully round (only shallow flats)
X0, Y0, X1, Y1 = START_AREA


class Cam:
    pass


def cameras(setup):
    """cameras (top, w0, w1) of setup.json"""
    o = []
    for k in setup['cameras']['cams']:
        c = Cam()
        n = c.name = k['name']
        W, H = c.W, c.H = k['W'], k['H']
        K = c.K = np.array(k['K'], float).reshape(3, 3)
        mx, my = cv2.initUndistortRectifyMap(K, np.array(k['coeffs']), None, K, (W, H), cv2.CV_32FC1)
        c.undist = torch.as_tensor(
            np.stack([2 * mx / (W - 1) - 1, 2 * my / (H - 1) - 1], -1), device='cuda', dtype=torch.float
        )[None]
        c.dscale = k['scale'] / setup['depth_over_true'][n]
        o.append(c)
    return o


def syms(p):
    if object_shape.OBJ == 'lamp':
        return np.array(
            [trimesh.transformations.rotation_matrix(2 * np.pi * i / SYM[p], AXIS, np.zeros(3)) for i in range(SYM[p])]
        )
    return object_shape.shape(p)['sym']


_s = [None]


def nets():
    if _s[0] is None:
        _s[0] = (ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext())
    return _s[0]


def make(mesh, sym=None):
    s, r, g = nets()
    return FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        symmetry_tfs=sym,
        scorer=s,
        refiner=r,
        glctx=g,
        debug=0,
        debug_dir=WORK + 'cache/foundationpose',
    )


def render(est, K, pose, H, W):
    p = torch.as_tensor(
        pose @ np.linalg.inv(est.get_tf_to_centered_mesh().cpu().numpy()), device='cuda', dtype=torch.float
    )[None]
    c, d, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=p, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
    return c[0].cpu().numpy(), d[0].cpu().numpy()


def fit(rd, depth, mask):
    r = rd > 0
    iou = (r & mask).sum() / max((r | mask).sum(), 1)
    o = r & mask & (depth > 0)
    e = (depth - rd)[o] * 1000
    return (
        dict(
            iou=round(float(iou), 3),
            depth_med_mm=round(float(np.median(e)), 1),
            depth_absmed_mm=round(float(np.median(abs(e))), 1),
            n=int(o.sum()),
        )
        if o.sum()
        else dict(iou=float(iou), n=0)
    )


def find(E, cam, f):
    """first poses from the top camera alone: every part against every dark blob of a possible size, best one-to-one assignment (any number of parts)"""
    from scipy.optimize import linear_sum_assignment

    rgb, d = f['np']
    m = cv2.morphologyEx((rgb.max(-1) < 110).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    k, l, s, _ = cv2.connectedComponentsWithStats(m)
    e = {p: np.sort(mesh(p).extents) for p in names}
    lo = min(0.35 * x[0] * x[1] for x in e.values())
    hi = max(1.8 * x[1] * x[2] for x in e.values())
    B = []  # smallest and largest area (m2) a part can show
    for j in range(1, k):
        x, y, w, h, a = s[j]
        if a < 150 or x <= X0 or y <= Y0 or x + w >= X1 or y + h >= Y1:
            continue
        z = d[l == j]
        z = z[z > 0]
        z = float(np.median(z)) if len(z) > 30 else 0.0
        if z and lo < a * z * z / (cam.K[0, 0] * cam.K[1, 1]) < hi:
            B.append(l == j)
    if len(B) < len(names):
        raise SystemExit(
            f'found only {len(B)} dark shapes for {len(names)} parts: lay every part flat, apart from the others and away from the arms'
        )
    Q = {}
    for p in names:
        for b, x in enumerate(B):
            E[p].register(K=cam.K, rgb=rgb, depth=d, ob_mask=x, iteration=5)
            X = E[p].pose_last.reshape(4, 4).clone()
            Q[p, b] = (
                X,
                fit(
                    render(E[p], cam.K, (X @ E[p].get_tf_to_centered_mesh()).cpu().numpy().reshape(4, 4), cam.H, cam.W)[
                        1
                    ],
                    d,
                    x,
                ),
            )
    a = linear_sum_assignment([[-Q[p, b][1]['iou'] for b in range(len(B))] for p in names])[1]
    [print('start', p, Q[p, b][1]) for p, b in zip(names, a)]
    return {p: Q[p, b][0] for p, b in zip(names, a)}


class Start:
    """loads FoundationPose once; poses(frame) -> {part: 4x4 pose of the centred mesh in the top camera frame}"""

    def __init__(s, cams):
        s.cam = cams[0]
        s.E = {p: make(part_mesh(p), syms(p)) for p in names}

    def poses(s, rgb, d):
        c = s.cam
        r = torch.as_tensor(np.ascontiguousarray(rgb)).cuda(non_blocking=True).float().permute(2, 0, 1)[None]
        D = torch.as_tensor(np.ascontiguousarray(d).astype(np.int32)).cuda(non_blocking=True).float()
        r = F.grid_sample(r, c.undist, mode='bilinear', align_corners=True)
        D = F.grid_sample(D[None, None] * c.dscale, c.undist, mode='nearest', align_corners=True)[0, 0]
        f = dict(np=(r[0].permute(1, 2, 0).round().byte().cpu().numpy(), D.cpu().numpy()))
        return {p: x.cpu().numpy() for p, x in find(s.E, c, f).items()}
