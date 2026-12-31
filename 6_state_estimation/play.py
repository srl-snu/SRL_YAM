"""play.py cams|joints REC START_FRAME T0: a recording at real speed on stdout, in the formats of robot_pc/cameras.py and
robot_pc/joints.py. T0 = clock time at which the picture START_FRAME is "taken". Used by live.py --rec."""

import json
import os
import struct
import sys
import time

import numpy as np

from recording import rec3

if len(sys.argv) != 5:
    sys.exit(__doc__)
kind, rec, a, T0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
out = sys.stdout.buffer
h, C = rec3(rec)
off = T0 - C[0][a]['tc'] / 1000
if kind == 'cams':
    L = sorted((x['tc'], j, i) for j, c in enumerate(C) for i, x in enumerate(c) if x['tc'] >= C[0][a]['tc'] - 40)
    out.write(json.dumps(h).encode().ljust(8192))
    out.flush()
    LAG = {
        0: 0.032,
        1: 0.010,
        2: 0.010,
    }  # measured once, live: seconds from taking a picture until the program had it
    for t, j, i in L:
        x = C[j][i]
        c, d = np.array(x['color']), np.array(x['depth'])
        w = t / 1000 + off + LAG[j] - time.time()
        if w > 0:
            time.sleep(w)
        out.write(struct.pack("<qqqddd", j, x['nc'], x['nd'], x['tc'], x['td'], time.time()))
        out.write(c.tobytes())
        out.write(d.tobytes())
        out.flush()
else:
    f = rec[:-5] + '.joints'
    b = open(f if os.path.exists(f) else os.path.dirname(rec) + '/joints_all.bin', 'rb').read()
    o = 0
    n = struct.calcsize('<iqddi')
    while o + n <= len(b):
        k, s, t, ta, m = struct.unpack('<iqddi', b[o : o + n])
        if k not in (9, 30) or not 0 < m < 100000:
            o += 1
            continue
        e = o + n + m
        if k == 9 and t + off > T0 - 1.5:
            w = ta + off - time.time()
            if w > 0:
                time.sleep(w)
            out.write(b[o:e])
            out.flush()
        o = e
time.sleep(1)
