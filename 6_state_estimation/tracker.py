"""Tracks all parts of one object with one fixed and two moving (wrist) cameras.

Every part keeps a few pose guesses. For each new picture every guess is tried as "stands still", "moves with the left
gripper" and "moves with the right gripper", plus small random changes. All of them are drawn into small crops of all
cameras and compared with the pictures (outline + depth); the robot and the other parts may cover a part. The guess with
the lowest cost over the last pictures is the output.

All numbers about shape come from the meshes (object_shape.py). General rules only: parts cannot pass through each other,
the grippers or the table; a part that lies free rests stably (weak); parts that are plugged into each other and keep
their relative pose for 150 good pictures may be followed as one shape while they are hard to see.

s = self, s.parts = part names, s.st[p] = state of part p: X = guesses (4x4 poses in the top camera frame, best first),
S = their costs, src = 0 still / 1 moves with left / 2 moves with right gripper.
"""

import cv2
import numpy as np
import nvdiffrast.torch as dr
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh

from arm import SIDE, Robot
from config import CH, CW, TOP_VIEW
from object_shape import names as NAMES
from object_shape import part_mesh, shape

PN = [*NAMES, 'joint', 'pair']  # 'joint': two plugged-in parts as one shape, 'pair': the same two as they lie now
NP = len(PN)
ID = {p: i for i, p in enumerate(PN)}


def tcu(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float, device='cuda')


def small(p, n=700):
    """mesh of part p with about n triangles"""
    m = part_mesh(p)
    q = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    q.merge_close_vertices(1e-5)
    q = q.simplify_quadric_decimation(n)
    return np.asarray(q.vertices), np.asarray(q.triangles)


def rodr(w):
    """rotation vectors (...,3) -> matrices"""
    a = w.norm(dim=-1).clamp(min=1e-9)
    k = w / a[..., None]
    x, y, z = k.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*x.shape, 3, 3)
    s, c = torch.sin(a)[..., None, None], torch.cos(a)[..., None, None]
    return torch.eye(3, device=w.device) + s * K + (1 - c) * (K @ K)


def rod1(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


class Tracker:
    # cost weights; lengths in mm
    LEAK = 0.88
    NM = 6
    Z0 = 8.0
    Z1 = 20.0
    S1, S2, N1, N2 = 40, 56, 14, 20  # crop sizes and number of random changes in the two rounds
    ND = 112  # directions tried when searching from nothing
    wF = 0.15  # weight: a free part rests stably
    wP = 0.35  # weight: parts do not pass through each other
    TOL = 0.0025  # ... by more than this (m)
    wJ = 0.3  # weight: plugged-in parts stay together
    SURE = 0.02  # below this extra picture cost of a 10 deg lean the angle counts as not seen (set on two recordings)
    last = None
    jhalf = 0
    ck = 0
    cp = -1

    def __init__(s, cams, A, seed=0):
        """cams: list of start.Cam (top, w0, w1), A: arm.Arms with the joint readings"""
        s.sh = {p: shape(p) for p in NAMES}
        s.cams = cams
        s.A = A
        s.RD = Robot(A)
        s.RD.Fb = torch.as_tensor(s.RD.F, device='cuda').int()
        s.parts = NAMES
        s.g = dr.RasterizeCudaContext()
        s.rg = torch.Generator(device='cuda').manual_seed(seed)
        s.N = len(cams)
        s.i = -1
        s.ev = []
        s.V = {}
        s.Fc = {}
        s.Pt = {}
        s.cen = {}
        for p in NAMES:
            v, f = small(p)
            s.V[p], s.Fc[p] = tcu(v), torch.as_tensor(f, device='cuda').int()
        s.near, s.far = 0.012, 3.0
        s.away = torch.eye(4, device='cuda', dtype=torch.float)
        s.away[2, 3] = -1.0
        s.st = {}
        s.table = None
        s.wr = tcu([0.0 if c.name == 'top' else 1.0 for c in cams])
        s.grasp = dict(left=None, right=None)
        s.gh = dict(left=[], right=[])
        s.pG0 = {}
        s.tch = {}
        s.solids()
        s.low = []
        s.mc = {}
        s.rad = {}
        s.Cp0 = {}
        for p in NAMES:
            b = np.asarray(part_mesh(p).bounds).mean(0)
            M = np.eye(4)
            M[:3, 3] = -b
            s.Cp0[p] = M  # start poses come for the centred mesh
        for p in NAMES:
            v = s.V[p]
            c = (v.amax(0) + v.amin(0)) / 2
            s.mc[p] = c
            s.rad[p] = float((v - c).norm(dim=1).max())
        for c in cams:
            x0, y0, k = (*TOP_VIEW, 2.0) if c.name == 'top' else (-16, -9, 2.0)
            fx, fy, cx, cy = (
                c.K[0, 0] / k,
                c.K[1, 1] / k,
                (c.K[0, 2] - x0 + 0.5) / k - 0.5,
                (c.K[1, 2] - y0 + 0.5) / k - 0.5,
            )
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            u, v = np.meshgrid(np.arange(CW), np.arange(CH))
            U, V = x0 + (u + 0.5) * k - 0.5, y0 + (v + 0.5) * k - 0.5
            g1 = s.und(c, U, V)
            ins = (U >= 0) & (U <= c.W - 1) & (V >= 0) & (V <= c.H - 1)
            s.low.append(
                dict(
                    K=K,
                    g1=g1,
                    ins=tcu(ins) > 0,
                    ray=tcu(np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1)),
                    thr=112.0 if c.name == 'top' else 100.0,
                )
            )
        s.Kl = tcu(np.stack([[l['K'][0, 0], l['K'][1, 1], l['K'][0, 2], l['K'][1, 2]] for l in s.low]))
        s.ray = torch.stack([l['ray'] for l in s.low])
        s.ins = torch.stack([l['ins'] for l in s.low])
        s.lev = []
        o = 0
        for j in range(4):
            w, h = CW >> j, CH >> j
            s.lev.append((o, w, h))
            o += w * h
        s.nat = o
        s.lo = torch.tensor([a for a, _, _ in s.lev], device='cuda')
        s.lw = torch.tensor([b for _, b, _ in s.lev], device='cuda')
        s.lh = torch.tensor([b for _, _, b in s.lev], device='cuda')
        s.full = s.pmat(
            torch.zeros((s.N, 2), device='cuda') + tcu([CW / 2 - 0.5, CH / 2 - 0.5]),
            tcu([2 / CW, 2 / CH])[None].repeat(s.N, 1),
            torch.arange(s.N, device='cuda'),
        )
        s.V2, s.F2 = {}, {}
        for p in NAMES:
            v, f = small(p, 240)
            s.V2[p], s.F2[p] = tcu(v), torch.as_tensor(f, device='cuda').int()
        s.nq = {}
        s.jok = 0
        s.jwr = 0
        s.one = False
        s.gp = [(b, x[:200]) for b, x in s.gp]
        rg = np.random.default_rng(0)
        s.cenN = {}
        s.G3 = {}
        s.pt = {}
        s.dn = {}
        s.ar = {}
        for p in NAMES:
            z = s.sh[p]
            m = part_mesh(p)
            s.cenN[p] = z['com'].astype(float)
            s.cen[p] = tcu(z['com'])
            d = rg.normal(size=(64, 3))
            v = np.asarray(m.vertices)
            ex = v[(v @ d.T).argmax(0)]
            q = trimesh.sample.sample_surface(m, 96, seed=0)[0]
            s.Pt[p] = tcu(np.vstack([ex, q]))
            s.pt[p] = q[::2].astype(float)
            s.dn[p] = tcu(trimesh.sample.sample_surface(m, 1000, seed=1)[0])
            s.ar[p] = float(m.area / 1000 * 1e4)
            s.G3[p] = (z['grid'], z['g0'], float(z['step']))
        s.grids()
        s.job = None
        s.nj = -1
        s.rj = None
        s.gh_ = False
        s.sw = torch.arange(s.N, device='cuda')
        s.J = {}
        s.pair = None
        s.jT = None
        s.tab()
        s.px = {p: min(1.0, (s.rad[p] / 0.06) ** 2) for p in NAMES}
        s.px['joint'] = s.px['pair'] = 1.0

    def solids(s):
        """random points on the surface of the hand and the two fingers"""
        RB = s.RD
        V = np.vstack([RB.V, RB.box])
        B = np.r_[RB.B, np.full(8, 9)]
        f = RB.F[(B[RB.F] >= 6).all(1) & (B[RB.F] <= 8).all(1)]
        t = V[f]
        ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        g = np.random.default_rng(0)
        s.gp = []
        for b in (6, 7, 8):
            m = B[f[:, 0]] == b
            k = g.choice(np.where(m)[0], 500, p=ar[m] / ar[m].sum())
            u = g.random((500, 2))
            u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
            s.gp.append((b, tcu(t[k, 0] + u[:, :1] * (t[k, 1] - t[k, 0]) + u[:, 1:] * (t[k, 2] - t[k, 0]))))

    def mid(s):
        """point between the finger tips, in the gripper frame"""
        if hasattr(s, '_mid'):
            return s._mid
        R_ = s.RD
        v = []
        for k in (7, 8):
            x = R_.V[R_.B == k] @ R_.tR[k - 7].T + R_.tp[k - 7]
            v.append(x[np.argsort(np.linalg.norm(x - R_.tp[:2].mean(0), axis=1))[-300:]].mean(0))
        s._mid = (v[0] + v[1]) / 2
        return s._mid

    def und(s, c, u, v):
        """grid for sampling the raw picture at undistorted pixel positions"""
        G = c.undist[0]
        H, W = c.H, c.W
        g = F.grid_sample(
            G.permute(2, 0, 1)[None],
            tcu(np.stack([2 * u / (W - 1) - 1, 2 * v / (H - 1) - 1], -1))[None],
            align_corners=True,
        )[0].permute(1, 2, 0)
        return g[None]

    def pmat(s, c, k, ci):
        """projection for a crop: centre c (canvas px), k = clip units per canvas px"""
        K = s.Kl[ci]
        P = torch.zeros((*k.shape[:-1], 4, 4), device='cuda', dtype=torch.float)
        f, n = s.far, s.near
        P[..., 0, 0] = K[..., 0] * k[..., 0]
        P[..., 0, 2] = (K[..., 2] - c[..., 0]) * k[..., 0]
        P[..., 1, 1] = K[..., 1] * k[..., 1]
        P[..., 1, 2] = (K[..., 3] - c[..., 1]) * k[..., 1]
        P[..., 2, 2] = (f + n) / (f - n)
        P[..., 2, 3] = -2 * f * n / (f - n)
        P[..., 3, 2] = 1
        return P

    def fit_table(s):
        l = s.low[0]
        m = (s.K[0] < 0.1) & (s.D[0] > 0.2) & (s.R[0] == 0)
        P = (l['ray'] * s.D[0][..., None])[m].cpu().numpy()
        b = None
        g = np.random.default_rng(0)
        for _ in range(200):
            a = P[g.choice(len(P), 3, replace=False)]
            n = np.cross(a[1] - a[0], a[2] - a[0])
            n /= np.linalg.norm(n) + 1e-12
            k = (abs((P - a[0]) @ n) < 0.004).sum()
            if b is None or k > b[0]:
                b = (k, n, a[0])
        Q = P[abs((P - b[2]) @ b[1]) < 0.005]
        o = Q.mean(0)
        n = np.linalg.svd(Q - o, full_matrices=False)[2][2]
        n *= -np.sign(n @ o)
        s.table = tcu(np.r_[n, -n @ o])
        print('table plane from', len(Q), 'of', len(P), 'points, distance of camera %.3f m' % (-n @ o), flush=True)

    def edges(s, f):
        """how far the wooden table reaches, in two directions on its plane"""
        c, l = s.cams[0], s.low[0]
        g = torch.as_tensor(np.array(f[0])).cuda().float().permute(2, 0, 1)[None]
        g = F.grid_sample(g, l['g1'], align_corners=True)[0]
        n = s.table[:3]
        ex = tcu([1.0, 0, 0])
        ex = ex - (ex @ n) * n
        ex = ex / ex.norm()
        ey = torch.linalg.cross(n, ex)
        P = l['ray'] * s.D[0][..., None]
        w = (s.D[0] > 0) & ((P @ n + s.table[3]).abs() < 0.012) & (g[0] - g[2] > 25) & (g[0] > 90)
        P = P[w]
        s.exy = torch.stack([ex, ey])
        q = P @ s.exy.T
        s.rect = torch.quantile(q[torch.randperm(len(q), device='cuda')[:200000]], tcu([0.003, 0.997]), dim=0)
        print('table %.2f x %.2f m' % tuple((s.rect[1] - s.rect[0]).tolist()), flush=True)

    def ontable(s, P, m=0.0):
        q = P @ s.exy.T
        return ((q > s.rect[0] - m) & (q < s.rect[1] + m)).all(-1)

    def free1(s, p):
        return s.i - s.tch.get(p, -999) < 45 or s.i < 30

    def by1(s, p):
        return next((a for a in ('left', 'right') if s.grasp[a] == p), None)

    def grids(s):
        P = [p for p in PN if p in s.G3]
        s.GT = torch.stack([tcu(s.G3[p][0]) for p in P])[:, None]
        s.g0 = torch.stack([tcu(s.G3[p][1]) for p in P])
        s.gs = tcu([s.G3[p][2] for p in P])
        n = max(len(z['rest']) for z in s.sh.values())
        s.rest = torch.zeros((NP, n, 3), device='cuda')
        for p in NAMES:
            r = s.sh[p]['rest']
            s.rest[ID[p], : len(r)] = tcu(r)

    def sdf(s, pid, q):
        """distance (m) of points q (m,...,3), given in the frame of shape pid (m), from its surface; inside negative"""
        m = len(q)
        x = (q.reshape(m, -1, 3) - s.g0[pid][:, None]) / s.gs[pid][:, None, None]
        o = (x - x.clamp(0, 95)).norm(dim=-1) * s.gs[pid][:, None]
        g = (x / 47.5 - 1).flip(-1).view(m, -1, 1, 1, 3)
        return (F.grid_sample(s.GT[pid], g, align_corners=True, padding_mode='border')[:, 0, :, 0, 0] + o).view(
            q.shape[:-1]
        )

    def sdn(s, p, q):
        """the same on the CPU for a few points q (...,3)"""
        g, g0, st = s.G3[p]
        x = (q - g0) / st
        c = np.clip(x, 0, 95)
        i = np.round(c).astype(int)
        return g[i[..., 0], i[..., 1], i[..., 2]] + np.linalg.norm(x - c, axis=-1) * st

    def gapN(s, p, A, B):
        """how far (mean, m) the surface of part p at pose A is from its surface at pose B; turns that leave the part unchanged give ~0"""
        r = np.linalg.inv(B) @ A
        q = np.einsum('...ij,kj->...ki', r[..., :3, :3], s.pt[p]) + r[..., None, :3, 3]
        return abs(s.sdn(p, q)).mean(-1)

    # ---- tables with one row per shape
    def tab(s):
        P = [p for p in PN if p in s.V]
        s.VT, s.FT = [], []
        for D, E in ((s.V2, s.F2), (s.V, s.Fc)):
            nv, nf = max(len(D[p]) for p in P), max(len(E[p]) for p in P)
            s.VT.append(torch.stack([F.pad(F.pad(D[p], (0, 1), value=1.0), (0, 0, 0, nv - len(D[p]))) for p in P]))
            s.FT.append(torch.stack([F.pad(E[p], (0, 0, 0, nf - len(E[p]))) for p in P]))
        s.cT = torch.stack([s.cen[p] for p in P])
        s.mT = torch.stack([s.mc[p] for p in P])
        s.rT = tcu([s.rad[p] for p in P])
        s.PtT = torch.stack([s.Pt[p] for p in P])

    def joinmesh(s, r, nm='joint'):
        """the two parts of s.pair as one shape (frame of the first)"""
        a, b = s.pair
        r = np.asarray(r, float)
        Q = tcu(r)
        for D, E in ((s.V, s.Fc), (s.V2, s.F2)):
            D['joint'] = torch.cat([D[a], D[b] @ Q[:3, :3].T + Q[:3, 3]])
            E['joint'] = torch.cat([E[a], E[b] + len(D[a])])
        v = s.V['joint']
        c = (v.amax(0) + v.amin(0)) / 2
        s.mc['joint'] = c
        s.rad['joint'] = float((v - c).norm(dim=1).max())
        s.cen['joint'] = c
        s.cenN['joint'] = c.cpu().numpy().astype(float)
        s.Pt['joint'] = torch.cat([s.Pt[a][::2], s.Pt[b][::2] @ Q[:3, :3].T + Q[:3, 3]])
        s.pt['joint'] = np.vstack([s.pt[a][::2], s.pt[b][::2] @ r[:3, :3].T + r[:3, 3]])
        e = float((v.amax(0) - v.amin(0)).max()) / 2 + 0.06
        g0 = c - e
        st = 2 * e / 95
        k = torch.arange(96, device='cuda') * st
        X = torch.stack(torch.meshgrid(k, k, k, indexing='ij'), -1) + g0
        d = torch.minimum(
            s.sdf(torch.tensor([ID[a]], device='cuda'), X[None])[0],
            s.sdf(torch.tensor([ID[b]], device='cuda'), ((X - Q[:3, 3]) @ Q[:3, :3])[None])[0],
        )
        s.G3['joint'] = (d.cpu().numpy(), g0.cpu().numpy().astype(float), st)
        if nm == 'pair' or 'pair' not in s.V:
            for D in (s.V, s.Fc, s.V2, s.F2, s.mc, s.rad, s.cen, s.Pt, s.cenN, s.pt, s.G3):
                D['pair'] = D['joint']
        s.grids()
        s.tab()
        # no resting rule for the joined shape: only what both parts have in common would be known

    def start(s, X):
        for p in s.parts:
            x = np.asarray(X[p], float)
            s.st[p] = dict(
                X=x[None].copy(),
                S=np.zeros(1),
                src=np.zeros(1, int),
                best=0,
                c=0.0,
                vis=np.zeros(s.N),
                agree=1.0,
                sup=1.0,
                good=0,
                moving=False,
                c3=x[:3, :3] @ s.cenN[p] + x[:3, 3],
                low=0,
            )

    # ---- drawing
    def tiles(s, pid, M, S, lite):
        """pid (n), M (n,4,4) clip-from-part -> depth (n,S,S), all in one large picture"""
        VT, FT = (s.VT[0], s.FT[0]) if lite else (s.VT[1], s.FT[1])
        nv, nf = VT.shape[1], FT.shape[1]
        a, b, d_ = 2 * s.far * s.near, s.far + s.near, s.far - s.near
        B = (2040 // S) ** 2
        o = []
        for k in range(0, len(M), B):
            q = pid[k : k + B]
            h = VT[q] @ M[k : k + B].transpose(1, 2)
            n = len(h)
            W = min(int(np.ceil(np.sqrt(n))), 2040 // S)
            H = -(-n // W)
            X, Y = -(-W * S // 8) * 8, -(-H * S // 8) * 8
            ix = torch.arange(n, device='cuda')
            tx, ty = (ix % W)[:, None], (ix // W)[:, None]
            w = h[..., 3]
            h = torch.stack(
                [
                    (h[..., 0] + w) * S / X + w * (2 * S / X * tx - 1),
                    (h[..., 1] + w) * S / Y + w * (2 * S / Y * ty - 1),
                    h[..., 2],
                    w,
                ],
                -1,
            ).view(1, -1, 4)
            T = (FT[q] + (ix * nv).int()[:, None, None]).view(-1, 3)
            r = dr.rasterize(s.g, h, T, resolution=[Y, X], grad_db=False)[0][0, : H * S, : W * S, 2:]
            r = r.view(H, S, W, S, 2).permute(0, 2, 1, 3, 4).reshape(H * W, S, S, 2)[:n]
            t = r[..., 1]
            own = (t > 0) & (torch.div(t - 1, nf, rounding_mode='floor') == ix[:, None, None])
            o.append(torch.where(own, a / (b - r[..., 0] * d_), torch.zeros_like(t)))
        return o[0] if len(o) == 1 else torch.cat(o)

    def safeb(s, pid, C):
        c = s.cT[pid]
        c = c.view(*c.shape[:-1], *[1] * (C.dim() - 2 - c.dim() + 1), 3)
        zc = (C[..., 2, :3] * c).sum(-1) + C[..., 2, 3]
        return torch.where((zc < 0.036)[..., None, None], s.away, C)

    def full3(s, P):
        """whole pictures of the parts P at their expected poses: (len(P),N,H,W)"""
        X = tcu(np.stack([s.pred[p] for p in P]))
        src = torch.as_tensor([int(s.st[p]['src'][0]) for p in P], device='cuda')
        pid = torch.as_tensor([ID[p] for p in P], device='cuda')
        C = s.safeb(pid, s.TT[src] @ X[:, None])
        M = (s.full[None] @ C).view(-1, 4, 4)
        V, Fa = s.VT[0], s.FT[0]
        k = len(P)
        V = torch.where(
            (torch.arange(len(V), device='cuda')[None] == pid[:, None])[..., None, None], V[None], tcu([0, 0, -5, 0])
        ).view(
            k, -1, 4
        )  # k x all shapes: only the wanted one
        V = V.repeat_interleave(s.N, 0) @ M.transpose(1, 2)
        g = (
            torch.arange(len(s.VT[0]), device='cuda').repeat_interleave(s.VT[0].shape[1])[None]
            == pid.repeat_interleave(s.N)[:, None]
        )[..., None]
        V = torch.where(g, V, tcu([0, 0, -5, 1.0]))
        T = (Fa + (torch.arange(len(Fa), device='cuda') * s.VT[0].shape[1]).int()[:, None, None]).view(-1, 3)
        r = dr.rasterize(s.g, V.contiguous(), T, resolution=[CH, CW], grad_db=False)[0]
        return torch.where(
            r[..., 3] > 0,
            2 * s.far * s.near / ((s.far + s.near) - r[..., 2] * (s.far - s.near)),
            torch.zeros_like(r[..., 3]),
        ).view(k, s.N, CH, CW)

    def cover(s, act):
        """for every followed shape: what may hide it, the dark pixels nothing else explains, reduced copies of the pictures"""
        P = [p for p in PN if p in s.st]
        s.pred = {p: s.carryN(s.st[p]['X'][:1])[int(s.st[p]['src'][0])][0] for p in P}
        Z = s.full3(P)
        nb = (Z > 0).float().sum((2, 3)).clamp(min=900.0)
        m = len(P)
        zf = F.max_pool2d(Z.view(m, s.N, CH, CW), 7, 1, 3)
        zf = torch.where(Z > 0, Z, zf)
        zf = torch.where(zf > 0, zf, 9.0)
        W = torch.tensor(
            [[q != p and q != 'joint' and not (p == 'joint' and q in s.pair) for q in P] for p in P], device='cuda'
        )
        Zf = torch.where(W[:, :, None, None, None], zf[None], 9.0).amin(1)
        Zf = torch.minimum(Zf, torch.where(s.rZ > 0, s.rZ, 9.0)[None])
        any_ = Zf < 8.9
        Zf = torch.where(any_, Zf, 0.0)
        front = (s.D[None] > 0) & any_ & (s.D[None] < Zf - 0.018)
        U = s.K[None] * (~any_ | front) * s.wU[None]
        e = lambda x: x[None].expand(m, -1, -1, -1)
        A = torch.stack([e(s.K), U, e(s.D), Zf, e(s.ins.float())], 2).view(m * s.N, 5, CH, CW)
        at = []
        for j, (o, w, h) in enumerate(s.lev):
            if j:
                x = F.avg_pool2d(A[:, :2], 2**j)[:, :, :h, :w]
                y = A[:, 2:, (2**j) // 2 :: 2**j, (2**j) // 2 :: 2**j][:, :, :h, :w]
                B = torch.cat([x, y], 1)
            else:
                B = A
            at.append(B.flatten(2))
        O = [q for q in NAMES if q in s.pred]
        s.oX = tcu(np.stack([s.pred[q] for q in O]))
        s.oI = torch.as_tensor([ID[q] for q in O], device='cuda')
        w = np.zeros((len(O), NP), np.float32)
        for a, q in enumerate(
            O
        ):  # what each followed shape must not pass through: every other part that is itself well seen
            for p in PN:
                w[a, ID[p]] = float(
                    p != q
                    and not (p in ('joint', 'pair') and s.pair and q in s.pair)
                    and s.st[q]['agree'] > 0.5
                    and s.st[q]['sup'] > 0.4
                )
        s.qP = torch.zeros((NP, 160, 3), device='cuda') + 9
        s.qA = torch.zeros((NP, 160), device='cuda')
        s.pP = torch.zeros((NP, 96, 3), device='cuda')
        s.pA = torch.zeros(NP, device='cuda')
        Wq = torch.stack([s.dn[q] @ s.oX[a, :3, :3].T + s.oX[a, :3, 3] for a, q in enumerate(O)])
        for p in P:  # the pieces of surface that could touch: nearest to the expected place
            u = ID[p]
            x = s.pred[p]
            Xp = tcu(x)
            on = [a for a in range(len(O)) if w[a, u] > 0]
            if not on:
                continue
            y = Wq[on].reshape(-1, 3)
            d = s.sdf(tcu([u]).long(), ((y - Xp[:3, 3]) @ Xp[:3, :3])[None])[0]
            k = d.topk(160, largest=False).indices
            a_ = tcu([s.ar[O[a]] for a in on]).repeat_interleave(1000)
            own = (
                s.dn[p]
                if p in s.dn
                else torch.cat(
                    [
                        s.dn[s.pair[0]][::2],
                        s.dn[s.pair[1]][::2] @ tcu(s.r if s.one else s.rj)[:3, :3].T
                        + tcu(s.r if s.one else s.rj)[:3, 3],
                    ]
                )
            )
            yw = own @ Xp[:3, :3].T + Xp[:3, 3]
            d2 = s.sdf(s.oI[on], ((yw[None] - s.oX[on][:, None, :3, 3]) @ s.oX[on][:, :3, :3])).amin(0)
            k2 = d2.topk(96, largest=False).indices
            for v in ((u, u + 1) if p == 'joint' else (u,)):
                s.qP[v] = y[k]
                s.qA[v] = a_[k]
                s.pP[v] = own[k2]
                s.pA[v] = s.ar[p] if p in s.ar else s.ar[s.pair[0]] + s.ar[s.pair[1]]
        s.jT = None
        if s.wJ and not s.one:
            for (a, b), j in s.J.items():
                if j['on'] and not s.by(a) and not s.by(b) and a in s.pred and b in s.pred:
                    r = j['r']
                    ri = np.linalg.inv(r)
                    A, B = s.pred[a], s.pred[b]
                    i = lambda u: torch.as_tensor([ID[x] for x in u], device='cuda')
                    s.jT = (
                        i((a, b)),
                        tcu(np.stack([B @ ri, A @ r])),
                        tcu(np.stack([ri, r])),
                        tcu(np.stack([B, A])),
                        i((b, a)),
                    )
                    break
        s.oW = tcu(w)
        s.flT = tcu([0.0 if p not in s.st or p == 'joint' or s.by(p) else 1.0 for p in NAMES] + [0.0, 0.0])
        s.at = torch.cat(at, 2).permute(1, 0, 2).reshape(5, -1)
        s.U = U
        s.UsT = torch.zeros((NP, s.N), device='cuda')
        s.nbT = torch.ones((NP, s.N), device='cuda')
        s.row = torch.zeros(NP, dtype=torch.long, device='cuda')
        ii = torch.as_tensor([ID[p] for p in P], device='cuda')
        s.UsT[ii] = U.sum((2, 3))
        s.nbT[ii] = nb
        s.row[ii] = torch.arange(m, device='cuda')
        s.P_ = P
        if 'joint' in P:
            j = ID['joint']
            s.row[j + 1] = s.row[j]
            s.UsT[j + 1] = s.UsT[j]
            s.nbT[j + 1] = s.nbT[j]

    def cropb(s, pid, X, S, grow):
        """crops around the poses X (m,4,4) of the shapes pid (m)"""
        m = len(X)
        C = s.T[None] @ X[:, None]
        mc, rad = s.mT[pid], s.rT[pid][:, None]
        t = (C[..., :3, :3] @ mc[:, None, :, None])[..., 0] + C[..., :3, 3]
        z = t[..., 2].clamp(min=0.03)
        K = s.Kl[None]
        u = K[..., 0] * t[..., 0] / z + K[..., 2]
        v = K[..., 1] * t[..., 1] / z + K[..., 3]
        h = (K[..., 0] * rad * grow / (z - 0.4 * rad).clamp(min=0.02)).clamp(6.0, 320.0)
        ci = s.sw
        P = s.pmat(torch.stack([u, v], -1), (1 / h)[..., None].expand(-1, -1, 2), ci[None].expand(m, -1))
        k = 2 * h / S
        l = torch.log2(k).round().long().clamp(0, 3)
        g = torch.arange(S, device='cuda') + 0.5 - S / 2
        x = u[..., None] + g * k[..., None]
        y = v[..., None] + g * k[..., None]
        q = (2.0**l)[..., None]
        xi = torch.floor((x + 0.5) / q).long()
        yi = torch.floor((y + 0.5) / q).long()
        w, hh = s.lw[l][..., None], s.lh[l][..., None]
        ox = (xi >= 0) & (xi < w)
        oy = (yi >= 0) & (yi < hh)
        xi = torch.minimum(xi.clamp(min=0), w - 1)
        yi = torch.minimum(yi.clamp(min=0), hh - 1)
        ix = (
            (s.row[pid][:, None] * s.N + ci[None])[..., None, None] * s.nat
            + s.lo[l][..., None, None]
            + yi[..., :, None] * w[..., None]
            + xi[..., None, :]
        )
        a = s.at[:, ix]
        a[4] *= oy[..., :, None] & ox[..., None, :]
        return dict(a=a, P=P, S=S, ar=k * k)

    def costb(s, pid, Y, src, cr, full=False):
        """pid (m), Y (m,n,4,4) guesses in the m crops, src (m,n) still/left/right"""
        m, n = Y.shape[:2]
        S = cr['S']
        C = s.safeb(pid, s.TT[src] @ Y[:, :, None])
        r = s.tiles(
            pid[:, None, None].expand(m, n, s.N).reshape(-1), (cr['P'][:, None] @ C).view(-1, 4, 4), S, S <= 48
        ).view(m, n, s.N, S, S)
        K, U, D, Zf, I = (x[:, None] for x in cr['a'])
        norm = s.nbT[pid][:, None]
        Us = s.UsT[pid][:, None]
        on = r > 0
        vf = (on & ~((Zf > 0) & (Zf < r + 0.012))) * I
        e = (D - r) * 1000
        hv = D > 0
        nr = r < 0.08
        z0 = torch.where(nr, 14.0, s.Z0)
        w = torch.where(nr, 0.35, 1.0)
        far = ((e - z0) / s.Z1).clamp(0, 1) * hv * w
        ne = ((-e - z0) / s.Z1).clamp(0, 1) * hv
        ne = torch.where(e < -35, 0.35, ne) * w
        bad = torch.maximum(torch.maximum(1 - K, far), ne) * vf * s.alive[None, None, :, None, None]
        good = (vf - bad) * U
        ar = cr['ar'][:, None]
        B = bad.sum((3, 4)) * ar
        gd = good.sum((3, 4)) * ar
        c = ((Us - gd + B) / norm).sum(2)
        s.c0 = c
        R_, t = Y[..., :3, :3], Y[..., :3, 3]
        w3 = (R_ * s.table[:3, None]).sum(-2)
        h = ((w3 @ s.PtT[pid].transpose(1, 2)).amin(-1) + (t * s.table[:3]).sum(-1) + s.table[3]) * 1000
        g = ((-h - 4) / 10).clamp(0, 2)
        cen = (R_ @ s.cT[pid][:, None, :, None])[..., 0] + t
        fr = torch.ones_like(h)
        if s.tipG is not None:
            fr = ((s.sdf(pid, (s.tipG[None, None] - t[:, :, None]) @ R_) - 0.02).clamp(0, 0.04) / 0.04).amin(-1)
        g = g + 0.35 * fr * ((h - 8) / 15).clamp(0, 1)  # not floating away from every gripper
        if s.gpG is not None:
            g = g + 0.5 * ((s.sdf(pid, (s.gpG[None, None] - t[:, :, None]) @ R_) < -0.007).float().mean(2) * 150).clamp(
                max=1.0
            )  # no gripper inside the part
        q = cen @ s.exy.T
        c = (
            c + g + (torch.maximum(s.rect[0] - q, q - s.rect[1]).amax(-1) / 0.02).clamp(0, 2)
        )  # the middle of a part is over the table
        if s.wP and len(s.oI):  # not through another part
            ov = lambda d: ((-d - s.TOL) / 0.003).clamp(
                0, 1
            )  # surface of one part lying more than TOL inside the other, cm2, both ways (thin walls count)
            a1 = (ov(s.sdf(pid, (s.qP[pid][:, None] - t[:, :, None]) @ R_)) * s.qA[pid][:, None]).sum(-1)
            y = s.pP[pid][:, None] @ R_.transpose(-1, -2) + t[:, :, None]
            y = (y[None] - s.oX[:, None, None, None, :3, 3]) @ s.oX[:, None, None, :3, :3]
            a2 = (ov(s.sdf(s.oI, y)) * (s.pA[pid][:, None] * s.oW[:, pid][:, :, None])[..., None]).sum(-1).sum(0)
            c = c + s.wP * ((a1 + a2) / 2.0).clamp(max=1.0)
        if (
            s.wJ and s.jT is not None
        ):  # plugged together and held by nobody: stays together, unless the pictures clearly say otherwise
            k, Xe, r0, Xq, qi = s.jT
            w = (pid[:, None] == k[None]).float()
            if len(k) == 2:
                for a_ in (0, 1):
                    y = s.PtT[k[a_]][-48:] @ R_.transpose(-1, -2) + t[:, :, None]
                    g1 = s.sdf(k[a_ : a_ + 1], ((y - Xe[a_][:3, 3]) @ Xe[a_][:3, :3])[None])[0].abs().mean(-1)
                    y = s.PtT[qi[a_]][-48:] @ Xq[a_][:3, :3].T + Xq[a_][:3, 3]
                    y = ((y - t[:, :, None]) @ R_) @ r0[a_][:3, :3].T + r0[a_][:3, 3]
                    g2 = s.sdf(qi[a_ : a_ + 1], y[None])[0].abs().mean(-1)
                    c = c + s.wJ * (((torch.minimum(g1, g2) - 0.003) / 0.012).clamp(0, 1)) * w[:, a_ : a_ + 1]
        if (
            s.wF
        ):  # a part that touches the table and is not held rests stably, unless the pictures clearly say otherwise (at most wF, no opinion beyond 50 deg)
            tl = torch.rad2deg(
                torch.acos(
                    ((-s.table[:3] @ R_)[:, :, None] @ s.rest[pid].transpose(1, 2)[:, None])[:, :, 0]
                    .amax(-1)
                    .clamp(-1, 0.99999)
                )
            )
            c = (
                c
                + s.wF
                * (1 - torch.exp(-((tl / 7) ** 2)))
                * ((50 - tl) / 20).clamp(0, 1)
                * ((20 - h) / 8).clamp(0, 1)
                * s.flT[pid][:, None]
            )
        if not full:
            return c
        al = s.alive[None, None, :]
        return c, vf.sum((3, 4)) * ar * al, ((vf - bad).sum((3, 4)) * ar * al), gd

    def jitb(s, pid, X, n, mm, dg):
        """X (m,4,4) -> (m,n,4,4), small random changes about the part's middle, the first unchanged; mm, dg numbers or (m) tensors"""
        m = len(X)
        E = (
            torch.randn((m, n, 6), generator=s.rg, device='cuda')
            * torch.rand((m, n, 1), generator=s.rg, device='cuda') ** 2
        )
        mm = torch.as_tensor(mm, device='cuda', dtype=torch.float).view(-1, 1, 1)
        dg = torch.as_tensor(dg, device='cuda', dtype=torch.float).view(-1, 1, 1)
        E = torch.cat([E[..., :3] * mm / 1000, E[..., 3:] * dg * np.pi / 180], -1)
        E[:, 0] = 0
        c = (X[:, :3, :3] @ s.cT[pid][:, :, None])[..., 0] + X[:, :3, 3]
        Q = rodr(E[..., 3:]) @ X[:, None, :3, :3]
        Y = torch.zeros((m, n, 4, 4), device='cuda')
        Y[..., 3, 3] = 1
        Y[..., :3, :3] = Q
        Y[..., :3, 3] = c[:, None] + E[..., :3] - (Q @ s.cT[pid][:, None, :, None])[..., 0]
        return Y

    # ---- pictures of this moment
    def load(s, fr, tm, poses):
        s.i += 1
        s.tm = tm
        s.dead = [P is None for P in poses]
        Ti = np.stack([np.eye(4) if P is None else P for P in poses])
        s.TiN = Ti
        Tw = np.linalg.inv(Ti)
        s.pG = getattr(s, 'G', None)
        s.G = {}
        s.tipN = {}
        s.tips = {}
        RD = s.RD
        TT = [Tw]
        ML = []
        gp = []
        ql = {a: [s.A.q(a, t) for t in tm] for a in ('left', 'right')}
        Lk = {a: [None if q is None else s.A.links(a, q) for q in ql[a]] for a in ql}
        TB = {a: s.A.r[a]['TB'] for a in ql}
        for a in ql:
            G = None if Lk[a][0] is None else TB[a] @ Lk[a][0][-1]
            s.G[a] = G
            TT.append(
                Tw
                @ np.stack([np.eye(4) if G is None or L is None else TB[a] @ L[-1] @ np.linalg.inv(G) for L in Lk[a]])
            )
            if G is not None:
                x = (G @ np.r_[s.mid(), 1])[:3]
                s.tips[a] = (None, float(ql[a][0][6]))
                s.tipN[a] = x
        for ci in range(s.N):  # link poses of both arms at each camera's own time, in that camera
            for a in ('left', 'right'):
                q, L = ql[a][ci], Lk[a][ci]
                if L is None:
                    ML.append(np.zeros((10, 4, 4)))
                    continue
                g = float(np.clip(q[6], 0, 1.02)) * 0.0475
                M = list(L)
                for k in (0, 1):
                    T = np.eye(4)
                    T[:3, :3] = RD.tR[k]
                    T[:3, 3] = RD.tp[k] + RD.tR[k] @ (RD.ta[k] * g)
                    M.append(L[6] @ T)
                if ci == 0:
                    gp += [TB[a] @ M[k] for k in (6, 7, 8)]
                M.append(L[6] @ s.A.r[a]['X'])
                M = TB[a] @ np.stack(M)
                M = Tw[ci] @ M
                if s.dead[ci]:
                    M = M * 0
                if SIDE.get(s.cams[ci].name) == a:
                    M[9] = 0
                ML.append(M)
        n = s.N
        tip = np.stack(list(s.tipN.values())) if s.tipN else np.zeros((0, 3))
        gp = np.stack(gp) if gp else np.zeros((0, 4, 4))
        parts = [np.stack(ML), Ti, Tw, np.stack(TT), tip, gp, np.array([0.0 if d else 1.0 for d in s.dead])]
        U = torch.from_numpy(np.concatenate([x.ravel() for x in parts]).astype(np.float32)).cuda(non_blocking=True)
        o = []
        j = 0
        for x in parts:
            o.append(U[j : j + x.size].view(x.shape))
            j += x.size
        ML, s.Ti, s.T, s.TT, tip, gp, s.alive = o
        s.tipG = tip if len(tip) else None
        if not hasattr(s, 'gp3'):
            s.gp3 = torch.stack([x for _, x in s.gp])
        s.gpG = (
            ((s.gp3.repeat(len(gp) // 3, 1, 1) @ gp[:, :3, :3].transpose(1, 2)) + gp[:, None, :3, 3]).reshape(-1, 3)
            if len(gp)
            else None
        )
        if not hasattr(s, 'g1w'):
            s.VG = F.pad(
                torch.as_tensor(np.vstack([RD.V, RD.box]), dtype=torch.float, device='cuda'), (0, 1), value=1.0
            )
            BG = torch.as_tensor(np.r_[RD.B, np.full(len(RD.box), 9)], device='cuda').long()
            s.BG = (torch.arange(2, device='cuda')[:, None] * 10 + BG[None]).view(-1)
            s.VG = s.VG.repeat(2, 1)
            nr = len(BG)
            s.Fr = torch.cat([RD.Fb, RD.Fb + nr]).int()
            s.g1w = [l['g1'] for l in s.low]
            s.thr = tcu([l['thr'] for l in s.low])
            s.Pr = s.full.clone()
            s.Pr[:, 2, 2] = 100.004 / 99.996
            s.Pr[:, 2, 3] = -0.8 / 99.996
            s.pin = [
                (
                    torch.empty((c.H, c.W, 3), dtype=torch.uint8, device='cpu').pin_memory(),
                    torch.empty((c.H, c.W), dtype=torch.int16, device='cpu').pin_memory(),
                )
                for c in s.cams
            ]
        M = s.Pr[:, None] @ ML.view(n, 20, 4, 4)
        h = (M[:, s.BG] @ s.VG[None, :, :, None])[..., 0]
        w0 = h[..., 3:].abs() < 1e-9
        h = torch.where(w0, tcu([0, 0, -5, 1.0]), h)
        r = dr.rasterize(s.g, h.contiguous(), s.Fr, resolution=[CH, CW], grad_db=False)[0]
        s.R = torch.where(r[..., 3] > 0, 0.8 / (100.004 - r[..., 2] * 99.996), torch.zeros_like(r[..., 3]))
        Kk, Dd = [], []
        for (rgb, d), (pr, pd), g in zip(fr, s.pin, s.g1w):
            pr.numpy()[:] = rgb
            pd.numpy()[:] = np.asarray(d).view(np.int16) if d.dtype != np.int16 else d
            r = F.avg_pool2d(pr.cuda(non_blocking=True).amax(-1).float()[None, None], 3, 1, 1)
            Kk.append(F.grid_sample(r, g, align_corners=True)[0, 0])
            Dd.append(
                F.grid_sample(pd.cuda(non_blocking=True).float()[None, None], g, mode='nearest', align_corners=True)[
                    0, 0
                ]
            )
        s.K = ((s.thr[:, None, None] + 18 - torch.stack(Kk)) / 36).clamp(0, 1)
        s.D = torch.stack(Dd).clamp(min=0) * tcu([c.dscale for c in s.cams])[:, None, None] * s.alive[:, None, None]
        if s.table is None:
            s.fit_table()
            s.edges(fr[0])
        s.P3 = (s.ray * s.D[..., None]) @ s.Ti[:, :3, :3].transpose(1, 2)[:, None] + s.Ti[:, None, None, :3, 3]
        h = s.P3 @ s.table[:3] + s.table[3]
        ok = (s.D > 0) & (h > -0.012) & (h < 0.45) & s.ontable(s.P3, 0.03)
        s.wU = (
            torch.where(s.D > 0, ok.float(), (0.5 + 0.4 * s.wr[:, None, None]).expand_as(h))
            * s.alive[:, None, None]
            * s.ins
        )
        z = F.max_pool2d(s.R[None], 7, 1, 3)[0]
        s.rZ = torch.where(s.R > 0, s.R, z)
        s.oth = {}
        s.own = {}
        if s.st:
            s.contactN()

    # ---- small numpy helpers
    def carryN(s, X):
        o = [X]
        for a in ('left', 'right'):
            G, g = s.G.get(a), None if s.pG is None else s.pG.get(a)
            o.append(X if G is None or g is None else (G @ np.linalg.inv(g)) @ X)
        return np.stack(o)

    def mid3(s, p, X):
        return X[..., :3, :3] @ s.cenN[p] + X[..., :3, 3]

    def contactN(s):
        for a in ('left', 'right'):
            if a not in s.tips:
                s.grasp[a] = None if a not in s.pG0 else s.grasp[a]
                continue
            t, g = s.tipN[a], s.tips[a][1]
            h = s.gh[a]
            h.append(g)
            del h[:-12]
            steady = len(h) >= 8 and max(h[-5:]) - min(h[-5:]) < 0.03
            opening = len(h) > 5 and g - h[-6] > 0.06
            d = {p: float(s.sdn(p, (t - s.st[p]['X'][0][:3, 3]) @ s.st[p]['X'][0][:3, :3])) for p in s.parts}
            s.pG0[a] = 1
            if s.grasp[a] and (opening or g < 0.03 or d[s.grasp[a]] > 0.05):
                s.ev.append((s.i, s.grasp[a], a + ' released'))
                s.grasp[a] = None
            if not s.grasp[a] and steady and 0.03 < g < 0.93:
                p = min(d, key=d.get)
                if d[p] < 0.018 and (
                    s.st[p]['agree'] > 0.4 or np.sum(s.st[p]['vis']) < 150 * s.px[p] and s.i - s.st[p]['good'] < 60
                ):
                    s.grasp[a] = p
                    s.ev.append((s.i, p, a + ' holds'))
            for p in s.parts:
                if d[p] < 0.06:
                    s.tch[p] = s.i
        for p in s.parts:
            for q in s.parts:
                if (
                    q != p
                    and (q in s.grasp.values() or s.st[q]['moving'])
                    and s.sdn(
                        p,
                        (s.pt[q] @ s.st[q]['X'][0][:3, :3].T + s.st[q]['X'][0][:3, 3] - s.st[p]['X'][0][:3, 3])
                        @ s.st[p]['X'][0][:3, :3],
                    ).min()
                    < 0.02
                ):
                    s.tch[p] = s.i

    def blendN(s, p, A, B, w):
        ca, cb = s.mid3(p, A), s.mid3(p, B)
        D = B[:3, :3] @ A[:3, :3].T
        v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2
        O = B.copy()
        if np.linalg.norm(cb - ca) <= 0.008 and np.linalg.norm(v) <= 0.17:
            O[:3, :3] = rod1(v * w) @ A[:3, :3]
            O[:3, 3] = ca + (cb - ca) * w - O[:3, :3] @ s.cenN[p]
        return O

    def settle(s, p, n=None):
        k = s.st[p]
        X, S, src = k['X'], k['S'], k['src']
        k['best'] = 0
        if len(S) == 1:
            return
        S1 = S.copy()
        S1[0] -= 0.25
        o = np.argsort(S1, kind='stable')
        X, S1, src = X[o], S1[o], src[o]
        c = s.mid3(p, X)
        M = (np.linalg.norm(c[:, None] - c[None], axis=-1) < 0.007) & (s.gapN(p, X[:, None], X[None]) < 0.004)
        j = []
        for i in range(len(M)):
            if not any(M[i, q] for q in j):
                j.append(i)
            if len(j) == (n or s.NM):
                break
        j = [i for i in j if S1[i] < S1[j[0]] + 4.0]
        if o[j[0]] != 0:
            old = k['X'][0]
            s.ev.append(
                (
                    s.i,
                    p,
                    'other guess: %.0f mm %.0f deg'
                    % (
                        1000 * np.linalg.norm(s.mid3(p, X[j[0]]) - s.mid3(p, old)),
                        np.degrees(np.arccos(np.clip(X[j[0]][:3, 1] @ old[:3, 1], -1, 1))),
                    ),
                )
            )
        k.update(X=X[j], S=np.where(o[j] == 0, S1[j] + 0.25, S1[j]), src=src[j])

    # ---- one picture
    def trackall(s, act):
        L = []
        n1, n2 = s.N1, s.N2
        anyg = False
        for p in act:
            k = s.st[p]
            fr, by = s.free(p), s.by(p)
            q = (5 if not by else 4) if fr else 1
            for f in ('X', 'S', 'src'):
                k[f] = k[f][:q]
            use = [0]
            if fr:
                for j, a in ((1, 'left'), (2, 'right')):
                    if (
                        a in s.tips
                        and s.G[a] is not None
                        and s.pG
                        and s.pG.get(a) is not None
                        and s.sdn(p, (s.tipN[a] - k['X'][0][:3, 3]) @ k['X'][0][:3, :3]) < 0.08
                    ):
                        use.append(j)
            want = {None: -1, 'left': 1, 'right': 2}[by]
            C = s.carryN(k['X'])
            L.append((p, k, fr, by, use, want, C))
            anyg |= len(use) > 1
        cs = [0, 1, 2] if anyg else [0]
        row = [(l, g) for l in L for g in range(len(l[1]['S']))]
        m = len(row)
        pid = torch.as_tensor([ID[l[0]] for l, _ in row], device='cuda')
        fr = np.array([l[2] for l, _ in row])
        Xb = np.stack([[l[6][c][g] for c in cs] for l, g in row])
        X0 = np.stack([l[6][l[5] if l[5] in l[4] else 0][g] for l, g in row])
        P = np.zeros((m, len(cs)), np.float32)  # price of "moves with ..."
        for i, (l, g) in enumerate(row):
            for j, c in enumerate(cs):
                P[i, j] = (
                    (9e3 if c not in l[4] else 0.0)
                    + 0.04 * (c != l[1]['src'][g])
                    + (0.12 * (c != l[5]) if l[3] else 0.0)
                )
        Q = np.repeat(np.array([0.07 if l[3] else 0.03 for l, _ in row], np.float32)[:, None], n1, 1)
        Q[:, 0] = 0
        pen = tcu((P[:, :, None] + Q[:, None]).reshape(m, -1))
        frt = torch.as_tensor(fr, device='cuda')
        u = len(cs)
        a = torch.where(frt, 7.0, 2.0)
        Y = s.jitb(
            pid.repeat_interleave(u), tcu(Xb).view(-1, 4, 4), n1, a.repeat_interleave(u), a.repeat_interleave(u)
        ).view(m, u * n1, 4, 4)
        sg = torch.as_tensor(cs, device='cuda').repeat_interleave(n1)[None].expand(m, -1)
        ar = torch.arange(m, device='cuda')
        j = (s.costb(pid, Y, sg, s.cropb(pid, tcu(X0), s.S1, 1.4)) + pen).argmin(1)
        Y0 = Y[ar, j]
        s0 = sg[ar, j]
        cr = s.cropb(pid, Y0, s.S2, 1.25)
        se = s0[:, None].expand(-1, n2)
        pn = torch.full((n2,), 0.02, device='cuda')
        pn[0] = 0
        for st in ((3.0, 3.0), (1.2, 1.4)):
            Y = s.jitb(pid, Y0, n2, torch.where(frt, st[0], 1.2), torch.where(frt, st[1], 1.4))
            b, j = (s.costb(pid, Y, se, cr) + pn).min(1)
            Y0 = Y[ar, j]
        o = torch.cat([Y0.view(m, 16), b[:, None], s0[:, None].float()], 1).cpu().numpy().astype(float)
        i = 0
        for p, k, fr, by, use, want, C in L:
            lk = 0.95 if by else s.LEAK
            w = 0.12 if not fr else 0.35 if by else 0.8
            for g in range(len(k['S'])):
                x = o[i]
                c = int(x[17])
                B = x[:16].reshape(4, 4)
                k['X'][g] = s.blendN(p, C[c][g], B, w)
                k['S'][g] = k['S'][g] * lk + x[16] * (1 - lk) / (1 - s.LEAK)
                k['src'][g] = c
                i += 1
            s.settle(p)

    def measureall(s, P):
        pid = torch.as_tensor([ID[p] for p in P], device='cuda')
        X = tcu(np.stack([s.st[p]['X'][0] for p in P]))
        src = torch.as_tensor([int(s.st[p]['src'][0]) for p in P], device='cuda')
        c, vs, ag, gd = (x[:, 0] for x in s.costb(pid, X[:, None], src[:, None], s.cropb(pid, X, 56, 1.25), True))
        v = torch.cat([vs, ag.sum(1, True), gd.sum(1, True), c[:, None]], 1).cpu().numpy()
        for p, x in zip(P, v):
            k = s.st[p]
            k['vis'] = x[: s.N]
            t = float(k['vis'].sum())
            k['agree'] = float(x[s.N]) / t if t > 1 else 0.0
            k['sup'] = float(x[s.N + 1]) / t if t > 1 else 0.0
            k['c'] = float(x[-1])
            k['moving'] = bool(k['src'][0] > 0)
            k['c3'] = s.mid3(p, k['X'][0])
            k['low'] = k['low'] + 1 if k['agree'] < 0.45 and k['vis'].max() > 300 * s.px[p] else 0
            if k['agree'] > 0.6 and k['sup'] > 0.5 and t > 400 * s.px[p] or 'cg' not in k:
                k['good'] = s.i
                k['cg'] = k['c3']

    def certain(s, p):
        """how much worse the pictures fit when the part is leaned by 10 deg (least noticeable way, small shifts allowed, pictures only): near 0 = the angle cannot be seen right now"""
        k = s.st[p]
        X = k['X'][0]
        pid = torch.tensor([ID[p]], device='cuda')
        c3 = s.mid3(p, X)
        L = [X]
        for a in np.vstack(
            [np.eye(3), -np.eye(3), np.array([[1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1]]) / 2**0.5]
        ):
            Q = rod1(a * np.radians(10))
            Y = X.copy()
            Y[:3, :3] = X[:3, :3] @ Q
            Y[:3, 3] = c3 - Y[:3, :3] @ s.cenN[p]
            if s.gapN(p, Y, X) > 0.0015:
                L.append(Y)
        if len(L) == 1:
            return 9.0
        n = len(L)
        Y = tcu(np.stack(L)).repeat_interleave(12, 0)
        d = torch.randn((n * 12, 3), generator=s.rg, device='cuda') * 0.0025
        d[::12] = 0
        Y[:, :3, 3] += d
        z = torch.full((1, n * 12), int(k['src'][0]), device='cuda')
        s.costb(pid, Y[None], z, s.cropb(pid, tcu(X)[None], 56, 1.3))
        c = s.c0[0].view(n, 12).amin(1)
        return float(c[1:].amin() - c[0])

    def free(s, p):
        return any(s.free1(x) for x in s.pair) if p == 'joint' else s.free1(p)

    def by(s, p):
        return None if p == 'joint' else s.by1(p)

    def good(s, p, a=0.6):
        k = s.st[p]
        return k['agree'] > a and k['vis'].sum() > 400 * s.px[p]

    def plugged(s, a, b, r):
        """share of one part's surface that is inside the convex hull of the other"""
        f = lambda p, q: float((s.hull(p, q) < -0.003).mean())
        ri = np.linalg.inv(r)
        return max(f(a, s.pt[b] @ r[:3, :3].T + r[:3, 3]), f(b, s.pt[a] @ ri[:3, :3].T + ri[:3, 3]))

    def hull(s, p, q):
        z = s.sh[p]
        x = np.round((q - z['g0']) / z['step'])
        o = ((x < 0) | (x > 95)).any(-1)
        i = np.clip(x, 0, 95).astype(int)
        return np.where(o, 1.0, z['hull'][i[..., 0], i[..., 1], i[..., 2]])

    def joined(s):
        """which parts are plugged into each other and keep their relative pose"""
        if s.one:
            return
        for x, a in enumerate(s.parts):
            for b in s.parts[x + 1 :]:
                A, B = s.st[a]['X'][0], s.st[b]['X'][0]
                j = s.J.get((a, b))
                if j is None and np.linalg.norm(s.st[a]['c3'] - s.st[b]['c3']) > s.rad[a] + s.rad[b]:
                    continue
                if not (s.good(a) and s.good(b)):
                    continue
                r = np.linalg.inv(A) @ B
                j = s.J.setdefault((a, b), dict(r=r, R=[], n=0, bad=0, on=False))
                pl = s.plugged(a, b, r) > 0.04
                g = s.gap2(a, b, r, j['r'])
                if pl and g < 0.006:
                    j['n'] += 1
                    j['bad'] = 0
                    if j['n'] % 4 == 0:
                        j['R'].append(r)
                        del j['R'][:-15]
                        j['r'] = j['R'][s.mid_(a, b, j['R'])] if j['n'] % 32 == 0 and len(j['R']) > 4 else j['r']
                    if j['n'] >= 150 and not j['on']:
                        j['on'] = True
                        s.ev.append((s.i, b, 'joined to ' + a))
                else:
                    j['bad'] += 1
                    if not j['on'] and j['bad'] > 5:
                        s.J.pop((a, b))
                    elif j['on'] and j['bad'] > 25:
                        s.J.pop((a, b))
                        s.ev.append((s.i, b, 'no longer joined to ' + a))
                if j['on'] and (a, b) in s.J:
                    s.last = ((a, b), j['r'].copy(), s.i)

    def mid_(s, a, b, L):
        X = np.stack(L)
        return int(s.gap2(a, b, X[:, None], X[None]).sum(1).argmin())

    def gap2(s, a, b, r, q):
        return np.minimum(
            s.gapN(b, r, q), s.gapN(a, np.linalg.inv(r), np.linalg.inv(q))
        )  # turns that one of the two parts does not show do not count

    def low2(s, q):
        return min(s.st[p]['agree'] for p in q) < 0.45

    def single(s):
        """a joined pair is followed as one shape while it is hard to see and nobody holds it"""
        held = lambda q: any(s.grasp[g] in q for g in s.grasp)
        if s.one:
            q = s.pair
            a, b = (s.st[p] for p in q)
            s.jwr = (
                s.jwr + 1
                if any(k['vis'].sum() > 150 * s.px[p] and k['agree'] < 0.25 for p, k in ((q[0], a), (q[1], b)))
                else 0
            )
            s.jok = (
                s.jok + 1
                if all(k['agree'] > 0.6 for k in (a, b))
                and a['vis'].sum() + b['vis'].sum() > 900 * min(s.px[p] for p in q)
                else 0
            )
            if s.jwr > 20:
                s.J.pop(q, None)
                s.jwr = 0
                s.ev.append((s.i, q[1], 'not joined after all'))
            h = [k['agree'] > 0.6 and k['sup'] > 0.5 and k['vis'].sum() > 150 * s.px[p] for p, k in zip(q, (a, b))]
            bad = [(k['agree'] < 0.6 or k['sup'] < 0.45) and k['vis'].sum() > 300 * s.px[p] for p, k in zip(q, (a, b))]
            s.jhalf = s.jhalf + 1 if h[0] and bad[1] or h[1] and bad[0] else 0
            if s.jhalf > 30:
                s.J.pop(q, None)
                s.jhalf = 0
                s.ev.append(
                    (s.i, q[1], 'one part fits, the other does not: looked for separately')
                )  # wrong pose or wrong relative pose
            if held(q) or q not in s.J or s.jok > 12:
                s.one = False
                s.st.pop('joint', None)
                s.job = None
                s.ev.append((s.i, 'joint', 'followed as two parts'))
        if not s.one:
            for q, j in s.J.items():
                if not j['on'] or held(q) or not s.low2(q):
                    continue
                s.pair = q
                a, b = (s.st[p] for p in q)
                s.r = j['r'].copy()
                s.joinmesh(s.r)
                g = a if a['good'] >= b['good'] else b
                X = np.stack([a['X'][0], b['X'][0] @ np.linalg.inv(s.r)])
                s.st['joint'] = dict(
                    X=X,
                    S=np.zeros(2),
                    src=np.zeros(2, int),
                    best=0,
                    c=0.0,
                    vis=a['vis'],
                    agree=0.0,
                    sup=0.0,
                    good=g['good'],
                    moving=False,
                    c3=a['c3'],
                    cg=g['cg'],
                    low=0,
                )
                s.one = True
                s.jok = s.jwr = 0
                s.ev.append((s.i, 'joint', 'followed as one shape'))
                break

    def ghost(s):
        """two parts were joined once and now seem apart: keep testing whether the joined shape explains the pictures better than the two parts as they are believed to lie"""
        on = False
        if (
            not s.one
            and s.last is not None
            and (s.i - s.last[2] < 900 or any(s.st[p]['agree'] < 0.5 or s.st[p]['sup'] < 0.45 for p in s.last[0]))
        ):
            q, rj, _ = s.last
            a, b = (s.st[p] for p in q)
            held = any(s.grasp[g] in q and s.st[s.grasp[g]]['agree'] > 0.5 for g in s.grasp)
            r = np.linalg.inv(a['X'][0]) @ b['X'][0]
            on = not held and s.gap2(*q, r, rj) > 0.012
        if on:
            if s.pair != q or 'pair' not in s.V or s.rj is None or abs(s.rj - rj).max() > 1e-9:
                s.pair = q
                s.rj = rj.copy()
                s.joinmesh(rj)
            s.st['joint'] = dict(
                X=a['X'][:1].copy(),
                S=np.zeros(1),
                src=a['src'][:1].copy(),
                best=0,
                c=0.0,
                vis=a['vis'],
                agree=0.0,
                sup=0.0,
                good=min(a['good'], b['good']),
                moving=False,
                c3=(a['c3'] + b['c3']) / 2,
                low=0,
            )
            s.st['joint']['cg'] = s.st['joint']['c3']
            s.gr = r
        elif not s.one:
            s.st.pop('joint', None)
        s.gh_ = on

    def spread(s):
        k = s.st['joint']
        for p, Y in ((s.pair[0], k['X'][:1]), (s.pair[1], k['X'][:1] @ s.r)):
            s.st[p].update(X=Y.copy(), S=np.zeros(1), src=k['src'][:1].copy())

    def spots(s, p):
        k = s.st[p]
        ro = s.P_.index(p)
        v = torch.cat([((s.U[ro] > 0.6) & (s.D > 0))[:, ::3, ::3, None].float(), s.P3[:, ::3, ::3]], -1).cpu().numpy()
        Q = []
        reach = 0.09 + 0.05 * (s.i - k['good'])
        cg = k.get('cg')
        for ci in range(s.N):
            mk = cv2.morphologyEx(v[ci, ..., 0].astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            n, l, q, _ = cv2.connectedComponentsWithStats(mk)
            for j in sorted(range(1, n), key=lambda j: -q[j, 4])[:3]:
                if q[j, 4] < 20:
                    continue
                P = v[ci][l == j][:, 1:].astype(float)
                m = np.median(P, 0)
                P = P[np.linalg.norm(P - m, axis=1) < max(0.16, 2.2 * s.rad[p])]
                ends = [m]
                if len(P) > 30:
                    d = P - P.mean(0)
                    w, vh = np.linalg.eigh(d.T @ d)
                    a = d @ vh[:, 2]
                    lo, hi = np.quantile(a, [0.12, 0.88])
                    if hi - lo > 0.055:
                        ends += [np.median(P[np.argsort(abs(a - x))[:20]], 0) for x in (lo, hi)]
                for e, o in enumerate(ends):
                    d = o - s.TiN[ci][:3, 3]
                    o = o + d / np.linalg.norm(d) * 0.018
                    if cg is None or np.linalg.norm(o - cg) < reach:
                        Q.append((float(q[j, 4]) * (1 if e == 0 else 0.9), o))
        o = []
        for x in [k['c3']] + [o for _, o in sorted(Q, key=lambda x: -x[0])][:6]:
            if all(np.linalg.norm(x - y) > 0.012 for y in o):
                o.append(x)
        return o

    def look1(s, p):
        """search from nothing, first half: many directions at up to 4 places, the best 7 kept for the next picture"""
        if not hasattr(s, 'dirs'):
            nd = s.ND
            d = np.arange(nd) + 0.5
            ph = np.arccos(1 - 2 * d / nd)
            th = np.pi * (1 + 5**0.5) * d
            Rs = []
            for v in np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]:
                t = np.cross([0.3, 0.5, 0.81], v)
                t /= np.linalg.norm(t)
                Rs.append(np.c_[t, v, np.cross(t, v)])
            s.dirs = tcu(np.stack(Rs))
        Q = s.spots(p)
        q = s.nq.get(p, 0)
        s.nq[p] = q + 3
        if len(Q) > 4:
            Q = [Q[0]] + [Q[1 + (q + i) % (len(Q) - 1)] for i in range(3)]
        o = tcu(np.stack(Q))
        nq = len(o)
        pv = (
            [tcu(x) for x in s.sh[p]['piv']]
            if p in s.sh
            else [s.cT[ID[p]]]
            + [
                s.cen[x] @ (tcu(s.r if s.one else s.rj)[:3, :3].T if x == s.pair[1] else torch.eye(3, device='cuda'))
                + (tcu(s.r if s.one else s.rj)[:3, 3] if x == s.pair[1] else 0)
                for x in s.pair
            ]
        )
        X = torch.zeros((nq, len(pv), s.ND, 4, 4), device='cuda')
        X[..., 3, 3] = 1
        X[..., :3, :3] = s.dirs
        for i, c in enumerate(pv):
            X[:, i, :, :3, 3] = o[:, None] - (s.dirs @ c)[None]
        X = X.view(nq * len(pv), s.ND, 4, 4)
        m = len(X)
        pid = torch.full((m,), ID[p], device='cuda')
        C0 = torch.eye(4, device='cuda').repeat(m, 1, 1)
        C0[:, :3, 3] = o.repeat_interleave(len(pv), 0) - s.mT[ID[p]]
        z = torch.zeros((m, s.ND), dtype=torch.long, device='cuda')
        c = s.costb(pid, X, z, s.cropb(pid, C0, 32, 1.9)).view(-1)
        j = c.topk(20, largest=False).indices
        X = X.view(-1, 4, 4)[j]
        pid = pid[:1].expand(20)
        Y = s.jitb(pid, X, 14, 12.0, 18.0)
        b, j = s.costb(pid, Y, z[:1, :14].expand(20, 14), s.cropb(pid, X, 32, 1.5)).min(1)
        X = Y[torch.arange(20, device='cuda'), j]
        s.job = (p, X[b.topk(7, largest=False).indices])

    def look2(s):
        p, X = s.job
        s.job = None
        k = s.st.get(p)
        if k is None:
            return
        for mm, dg, n, kp, S in ((8.0, 12.0, 16, 5, 40), (4.0, 5.0, 16, 3, 40), (2.0, 2.5, 18, 2, 56)):
            last = kp == 2
            m = len(X)
            X_ = torch.cat([X, tcu(k['X'][:1])]) if last else X
            pid = torch.full((len(X_),), ID[p], device='cuda')
            Y = s.jitb(pid, X_, n, mm, dg)
            sr = torch.zeros((len(X_), n), dtype=torch.long, device='cuda')
            if last:
                sr[m:] = int(k['src'][0])
            c = s.costb(pid, Y, sr, s.cropb(pid, X_, S, 1.4))
            c0 = c[-1, 0]
            b, j = c[:m].min(1)
            X = Y[torch.arange(m, device='cuda'), j]
            b, j = b.topk(min(kp, m), largest=False)
            X = X[j]
        if s.gh_ and p == 'joint':
            r = s.gr
            s.joinmesh(r, 'pair')
            s.joinmesh(s.rj)
            q = torch.full((1,), ID['pair'], device='cuda')
            Xp = tcu(k['X'][:1])
            c0 = s.costb(q, Xp[:, None], sr[-1:, :1], s.cropb(q, Xp, 56, 1.4))[0, 0]
            o = torch.cat([X[0].reshape(16), b[:1], c0[None]]).cpu().numpy().astype(float)
            if o[16] < o[17] - 0.25:
                Y = o[:16].reshape(4, 4)
                s.ev.append((s.i, 'joint', 'found again as one shape, cost %.2f instead of %.2f' % (o[16], o[17])))
                for u, Z in ((s.pair[0], Y), (s.pair[1], Y @ s.rj)):
                    s.st[u].update(X=Z[None].copy(), S=np.zeros(1), src=np.zeros(1, int))
                s.r = s.rj.copy()
                s.J[s.pair] = dict(r=s.rj.copy(), R=[], n=150, bad=0, on=True)
                s.jok = 0
                s.jwr = 0
                k.update(X=Y[None].copy(), S=np.zeros(1), src=np.zeros(1, int))
                s.one = True
                s.gh_ = False
            return
        o = torch.cat([X.view(-1, 16), b[:, None], c0.expand(len(X), 1)], 1).cpu().numpy().astype(float)
        X = o[:, :16].reshape(-1, 4, 4)
        S = (
            k['S'][0]
            + (o[:, 16] - o[:, 17]) * 4
            + (1.5 if s.by(p) else np.where(np.linalg.norm(s.mid3(p, X) - k['c3'], axis=1) < 0.03, 0.25, 0.6))
            + (1.2 if p == 'joint' and k['agree'] > 0.45 and s.i - k['good'] < 60 else 0.0)
        )
        if 'cg' in k:
            m = np.linalg.norm(s.mid3(p, X) - k['cg'], axis=1) < 0.06 + 0.05 * (s.i - k['good'])
            X, S = X[m], S[m]
        if len(X):
            k['X'] = np.concatenate([k['X'], X])
            k['S'] = np.r_[k['S'], S]
            k['src'] = np.r_[k['src'], np.zeros(len(X), int)]
            s.settle(p, s.NM)

    def step(s, fr, tm, poses):
        s.load(fr, tm, poses)
        s.single()
        s.ghost()
        act = [p for p in s.parts if not (s.one and p in s.pair)] + (['joint'] if s.one else [])
        s.cover(act)
        s.trackall(act)
        if s.one:
            s.spread()
        s.measureall(act + (list(s.pair) if s.one else []))
        s.joined()
        if s.job is not None:
            s.look2()
            return
        lost = [p for p in act if s.st[p]['agree'] < 0.45]
        s.ck += 1
        if s.ck >= 3 and not lost:  # instead of a search: can the angle of one part be seen at present?
            s.ck = 0
            s.cp += 1
            p = s.parts[s.cp % len(s.parts)]
            k = s.st[p]
            k['sure'] = 0.5 * k.get('sure', 0.1) + 0.5 * min(s.certain(p), 0.5)
            return
        q = [p for p in act if s.free(p) or s.st[p]['low'] > 20]
        if not q and s.i % 5 == 0:
            q = act[s.i // 5 % len(act) :][:1]  # parts nobody touched are searched afresh now and then as well
        if s.gh_:
            if s.i % 6 < 2:
                s.look1('joint')
                return
        if q:
            s.nj += 1
            s.look1(q[s.nj // 2 % len(q)] if s.nj % 2 else min(q, key=lambda p: min(s.st[p]['agree'], s.st[p]['sup'])))
        if s.job is not None and s.job[0] in lost:
            s.look2()  # a lost part: both halves of the search in one picture

    def status(s, p):
        """(state, confidence 0..1): seen, covered (little of it visible, pose carried on), held (by a gripper), lost"""
        k = s.st[p]
        t = float(np.sum(k['vis']))
        c = min(k['agree'], k['sup']) if t > 1 else 0.0
        ok = c > 0.5 and t > 150 * s.px[p]
        if s.by(p) and (c > 0.35 or t < 150 * s.px[p]):
            return 'held', c
        if ok:
            return 'seen', c
        if t < 150 * s.px[p] and s.i - k['good'] < 45 and s.i - s.tch.get(p, -999) > 45:
            return 'covered', c
        return 'lost', c

    def sure(s, p):
        return s.st[p].get('sure', 0.0) >= s.SURE

    def pose(s, p):
        return s.st[p]['X'][0].copy()
