"""The ChArUco board: 14 x 9 squares of 20 mm, 15 mm markers, DICT_5X5. Print it with:  python board.py board.png"""

import sys

import cv2
import numpy as np

A = cv2.aruco
SQ = 0.02
NX, NY = 14, 9
bd = A.CharucoBoard((NX, NY), SQ, 0.75 * SQ, A.getPredefinedDictionary(A.DICT_5X5_1000))
dp = A.DetectorParameters()
dp.cornerRefinementMethod = A.CORNER_REFINE_SUBPIX
det = A.CharucoDetector(bd, A.CharucoParameters(), dp)
OBJ = bd.getChessboardCorners()


def corners(g, up):
    G = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC) if up > 1 else g
    c, i, mc, mi = det.detectBoard(G)
    if i is None:
        return None, None, 0
    c = (c.reshape(-1, 2) + 0.5) / up - 0.5
    return c, i.ravel(), 0 if mi is None else len(mi)


def top_corners(g, up=6):
    """Board seen small (markers not decodable): align a drawing of the board to the image, then refine every checker corner.
    Orientation comes from the drawing match."""
    px = 40
    W_, H_ = NX * px, NY * px
    tpl = bd.generateImage((W_, H_), marginSize=0, borderBits=1)
    base = OBJ[:, :2] / SQ * px - 0.5
    m = cv2.morphologyEx((g < 110).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, l, q, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for j in range(1, n):
        if not (3000 < q[j, 4] < 200000):
            continue
        ct = max(cv2.findContours((l == j).astype(np.uint8), 0, 1)[0], key=cv2.contourArea)
        quad = cv2.approxPolyDP(cv2.convexHull(ct), 0.03 * cv2.arcLength(ct, True), True).reshape(-1, 2)
        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(ct))
        for k in range(4):
            h = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [W_, 0], [W_, H_], [0, H_]]), np.roll(np.float32(quad), k, 0)
            )
            w = cv2.warpPerspective(g, h, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            e = np.corrcoef(cv2.GaussianBlur(tpl, (0, 0), 8).ravel(), cv2.GaussianBlur(w, (0, 0), 8).ravel())[0, 1]
            if best is None or e > best[0]:
                best = (e, h)
    if best is None or best[0] < 0.25:
        print('  start match', None if best is None else round(float(best[0]), 3))
        return None
    H = best[1]
    try:
        cc, H = cv2.findTransformECC(
            cv2.GaussianBlur(tpl, (0, 0), 9),
            cv2.GaussianBlur(g, (0, 0), 0.6),
            H.astype(np.float32),
            cv2.MOTION_HOMOGRAPHY,
            (3, 150, 1e-7),
            None,
            1,
        )
    except cv2.error as e:
        print('  ECC', str(e)[:90])
        return None
    if cc < 0.6:
        print('  ECC low %.3f' % cc)
        return None
    print('  drawing-to-image correlation %.3f' % cc)
    c = cv2.perspectiveTransform(base.reshape(-1, 1, 2).astype(np.float32), H)
    G = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    r = cv2.cornerSubPix(G, ((c + 0.5) * up - 0.5).astype(np.float32), (up * 4, up * 4), (-1, -1), (3, 50, 1e-4))
    return (r.reshape(-1, 2) + 0.5) / up - 0.5


def pose(c, ids, K, k):
    """pose of the board from its corners -> 4x4, error in px"""
    x = cv2.undistortPoints(c.reshape(-1, 1, 2).astype(np.float64), K, k).reshape(-1, 2)
    O = OBJ[ids].astype(np.float64)
    f = K[0, 0]
    best = None
    for r, t, e in zip(*cv2.solvePnPGeneric(O, x.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)[1:]):
        r, t = cv2.solvePnPRefineLM(O, x.reshape(-1, 1, 2), np.eye(3), None, r, t)
        q = cv2.projectPoints(O, r, t, np.eye(3), None)[0].reshape(-1, 2)
        e = np.sqrt((((q - x) * f) ** 2).sum(1).mean())
        if best is None or e < best[0]:
            best = (e, r, t)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(best[1])[0]
    T[:3, 3] = best[2].ravel()
    return T, best[0]


def proj(T, K, k):
    return cv2.projectPoints(OBJ.astype(float), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, k)[0].reshape(-1, 2)


def align(g, T, K, k):
    """from a rough board pose: align a drawing of the board to the picture -> 104 corners, board pose"""
    P = proj(T, K, k)
    px = 40
    H = cv2.findHomography((OBJ[:, :2] / SQ * px - 0.5).astype(np.float32), P.astype(np.float32))[0]
    tp = cv2.GaussianBlur(bd.generateImage((NX * px, NY * px), marginSize=0, borderBits=1), (0, 0), 9)
    try:
        cc, H = cv2.findTransformECC(
            tp,
            cv2.GaussianBlur(g, (0, 0), 0.6),
            H.astype(np.float32),
            cv2.MOTION_HOMOGRAPHY,
            (3, 200, 1e-7),
            None,
            1,
        )
    except cv2.error:
        return None
    if cc < 0.6:
        return None
    P = cv2.perspectiveTransform((OBJ[:, :2] / SQ * px - 0.5).reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    return P, pose(P, np.arange(104), K, k)[0]


def top_pose(g, K, k, starts=()):
    """board pose in the top camera (seen small there), from rough start poses"""
    c = top_corners(g)
    if c is not None:
        starts = [pose(c, np.arange(104), K, k)[0], *starts]
    for T in starts:
        r = align(g, T, K, k)
        if r is not None:
            return r[1], r[0]
    return None, None


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    cv2.imwrite(sys.argv[1], bd.generateImage((NX * 200, NY * 200)))
    print('print it so that one square is exactly 20 mm wide (the whole board 280 x 180 mm)')
