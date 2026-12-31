"""Shape of the parts. One object = one small file objects/NAME.json (meshes, scale), chosen with OBJ=NAME (default lamp).

Everything else is computed here from the meshes and cached. Check a new object with:  OBJ=NAME python object_shape.py
"""

import json
import os

import numpy as np
import trimesh

from config import HERE, MESHES, WORK

OBJ = os.environ.get('OBJ', 'lamp')
CFG = json.load(open(HERE + f'objects/{OBJ}.json'))
names = tuple(CFG['parts'])
G = 96


def mesh(p):
    m = trimesh.load(os.path.join(MESHES, CFG['folder'], CFG['parts'][p]), force='mesh', process=False)
    return trimesh.Trimesh(m.vertices * CFG['scale'], m.faces, vertex_normals=m.vertex_normals, process=False)


def part_mesh(p):
    """mesh of part p in one dark colour, as FoundationPose should see it"""
    m = mesh(p)
    m.visual = trimesh.visual.ColorVisuals(
        m, vertex_colors=np.tile([38, 38, 42, 255], (len(m.vertices), 1)).astype(np.uint8)
    )
    return m


def solid(m, h):
    """filled voxels (also for meshes that are not closed): what cannot be reached from outside; origin of voxel 0"""
    from scipy import ndimage as nd

    n = int(min(4e6, max(4e5, 6 * m.area / h**2)))
    q = np.vstack([trimesh.sample.sample_surface(m, n, seed=0)[0], m.vertices])
    o = m.bounds[0] - 3 * h
    k = np.floor((q - o) / h).astype(int)
    S = np.zeros(np.ceil((m.bounds[1] - o) / h).astype(int) + 4, bool)
    S[tuple(k.T)] = True
    l, _ = nd.label(~S)
    return l != l[0, 0, 0], S, o


def shape(p):
    """everything the tracker needs to know about a part (cached): signed distance grid (inside negative), middle, resting directions, symmetry turns, ends"""
    f = WORK + f'cache/shape/{OBJ}_{p}.npz'
    src = os.path.join(MESHES, CFG['folder'], CFG['parts'][p])
    if os.path.exists(f) and os.path.getmtime(f) > max(
        os.path.getmtime(src), os.path.getmtime(HERE + f'objects/{OBJ}.json')
    ):
        return dict(np.load(f))
    from scipy import ndimage as nd
    from scipy.spatial import ConvexHull

    m = mesh(p)
    h = max(0.001, m.extents.max() / 200)
    B, S, o = solid(m, h)
    din = nd.distance_transform_edt(B) * h
    dout = nd.distance_transform_edt(~B) * h
    sd = np.where(B, -din + h / 2, dout - h / 2)
    com = (np.argwhere(B).mean(0) + 0.5) * h + o
    e = m.extents.max() / 2 + 0.06
    mid = m.bounds.mean(0)
    g = mid - e
    st = 2 * e / (G - 1)
    ax = [(g[i] + np.arange(G) * st - o[i]) / h - 0.5 for i in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing='ij'))
    lim = np.array(B.shape)[:, None, None, None] - 1
    Xc = np.clip(X, 0, lim)
    grid = nd.map_coordinates(sd, Xc, order=1) + np.linalg.norm(
        (X - Xc) * h, axis=0
    )  # outside the voxel box: distance to the box is added
    # inside of the convex hull: what plugs into another part comes inside its hull
    H = ConvexHull(m.vertices)
    eq = H.equations
    P = np.stack(np.meshgrid(*[g[i] + np.arange(G) * st for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    hull = np.concatenate(
        [(P[k : k + 20000] @ eq[:, :3].T + eq[:, 3]).max(1) for k in range(0, len(P), 20000)]
    ).reshape(G, G, G)
    # directions that point down when the part rests stably: hull faces (merged) with the middle of mass well above them
    T = H.simplices
    V = m.vertices
    nr = eq[:, :3]
    ar = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    od = np.argsort(-ar)
    used = np.zeros(len(ar), bool)
    D = []
    for i in od:
        if used[i]:
            continue
        w = (nr @ nr[i] > np.cos(np.radians(4))) & (
            abs(V[T].reshape(-1, 3) @ nr[i] + eq[i, 3]).reshape(-1, 3).max(1) < 0.0015
        )
        used |= w
        d = nr[i]
        sup = V[np.unique(T[w])]
        sup = V[(V @ d + eq[i, 3]) > -0.0012]
        u = np.cross(d, [0.3, 0.5, 0.81])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        q = np.c_[sup @ u, sup @ v]
        c = np.r_[com @ u, com @ v]
        try:
            hq = ConvexHull(q).equations
            mg = -(hq[:, :2] @ c + hq[:, 2]).max()
        except Exception:
            continue
        ht = -(com @ d + eq[i, 3])
        if mg > 0 and np.degrees(np.arctan2(mg, ht)) > 4:
            D.append(d)  # must lean by more than 4 deg before it falls
    # round parts lying on their side touch the table along a line only: any side direction of least height counts as resting too
    y = np.arange(400) + 0.5
    ph = np.arccos(1 - 2 * y / 400)
    th = np.pi * (1 + 5**0.5) * y
    W = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    hv = V[H.vertices]
    ht = lambda w: (hv @ w.T).max(0) - com @ w.T
    for w in W:
        for sg in (0.2, 0.1, 0.05, 0.02, 0.01):
            c = w + np.random.default_rng(0).normal(size=(60, 3)) * sg
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            c = np.vstack([w, c])
            w = c[ht(c).argmin()]
        if not D or (np.array(D) @ w).max() < np.cos(np.radians(5)):
            D.append(w)
    rg = np.random.default_rng(2)
    nb = rg.normal(size=(600, 3))
    nb /= np.linalg.norm(nb, axis=1, keepdims=True)

    def low(w):
        c = w + nb * np.linspace(0.01, 0.12, 600)[:, None]
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        return ht(w[None])[0] <= ht(c).min() + 5e-5

    D = [w for w in D if low(w)]
    smp = trimesh.sample.sample_surface(m, 4000, seed=1)[0]
    look = lambda q: nd.map_coordinates(abs(grid), ((q - g) / st).T, order=1, mode='nearest')

    # turns that leave the part (nearly) unchanged, about axes through the middle of its box
    def off(Q):
        return np.quantile(look((smp - mid) @ Q.T + mid), 0.9)

    axs = np.vstack([np.eye(3), np.linalg.eigh(np.cov(smp.T))[1].T])
    Sy = [np.eye(3)]
    tol = max(0.0022, 0.02 * m.extents.max())
    from scipy.spatial.transform import Rotation as Ro

    for a in axs:
        for n in (36, 12, 8, 6, 5, 4, 3, 2):
            if max(off(Ro.from_rotvec(a * 2 * np.pi * k / n).as_matrix()) for k in range(1, n)) < tol:
                Sy += [Ro.from_rotvec(a * 2 * np.pi * k / n).as_matrix() for k in range(1, n)]
                break
    U = []
    [U.append(q) for q in Sy if not any(np.trace(q.T @ x) > 2.99 for x in U)]
    for _ in range(2):  # all combinations
        for a in list(U):
            for b in list(U):
                c = a @ b
                if len(U) < 400 and not any(np.trace(c.T @ x) > 2.99 for x in U):
                    U.append(c)
    U = np.array(U[:72])
    sy = np.tile(np.eye(4), (len(U), 1, 1))
    sy[:, :3, :3] = U
    sy[:, :3, 3] = mid - U @ mid
    w, vh = np.linalg.eigh(np.cov(smp.T))
    t = (smp - smp.mean(0)) @ vh[:, 2]
    piv = [com]
    if np.ptp(t) > 1.6 * np.ptp((smp - smp.mean(0)) @ vh[:, 1]):
        piv += [smp.mean(0) + vh[:, 2] * np.quantile(t, x) for x in (0.2, 0.8)]  # long part: also near both ends
    r = dict(
        grid=grid.astype(np.float32),
        hull=hull.astype(np.float32),
        g0=g,
        step=st,
        com=com,
        rest=np.array(D),
        sym=sy,
        piv=np.array(piv),
        ext=m.extents,
    )
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, **r)
    return r


if __name__ == '__main__':
    for p in names:
        r = shape(p)
        d = r['rest']
        print(
            p,
            'size mm',
            np.round(r['ext'] * 1000),
            'middle',
            np.round(r['com'] * 1000, 1),
            'grid step %.1f mm' % (r['step'] * 1000),
            'deepest inside %.1f mm' % (-r['grid'].min() * 1000),
            'symmetry turns',
            len(r['sym']),
            'resting directions',
            len(d),
            np.round(d[:3], 2).tolist(),
            'start points',
            np.round(r['piv'] * 1000).tolist(),
        )
