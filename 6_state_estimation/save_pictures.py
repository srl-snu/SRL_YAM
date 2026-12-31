"""save_pictures.py FOLDER SHMFILE: copies the pictures of a running live session from its shared memory (read only) into
FOLDER/pictures.raw3 (about 210 MB per second). Started by live.py."""

import json
import os
import struct
import sys
import time

import numpy as np

if len(sys.argv) != 3:
    sys.exit(__doc__)
D, F = sys.argv[1:3]
D = D.rstrip('/') + '/'
SL = 16
WH = [(1280, 720), (640, 360), (640, 360)]
SZ = [w * h * 5 for w, h in WH]
os.nice(5)
mm = np.memmap(F, mode='r', dtype='u1')
META = np.dtype([('seq', 'i8'), ('tc', 'f8'), ('nc', 'i8'), ('rx', 'f8')])
o = sum(z * SL for z in SZ)
M = np.ndarray((3, SL), META, mm, o)
out = open(D + 'pictures.raw3', 'wb', buffering=0)
out.write(json.dumps(dict(fps=30, cams=json.load(open(D + 'info.json'))['cameras'])).encode().ljust(8192))
last = [int(M['seq'][j].max()) - 1 for j in range(3)]
lost = [0] * 3
n = [0] * 3
t = q = time.time()
buf = [bytearray(z) for z in SZ]
while time.time() - t < 3 and os.path.exists(F):
    got = False
    for j in range(3):
        new = int(M['seq'][j].max())
        while last[j] < new:
            k = last[j] + 1
            s = k % SL
            if M['seq'][j, s] != k:
                lost[j] += 1
                last[j] = k
                continue
            a = sum(SZ[i] * SL for i in range(j)) + s * SZ[j]
            buf[j][:] = memoryview(mm)[a : a + SZ[j]]
            m = M[j, s].copy()
            if m['seq'] != k:
                lost[j] += 1
            else:
                out.write(struct.pack('<qqqddd', j, int(m['nc']), 0, m['tc'] * 1000, m['tc'] * 1000, m['rx']))
                out.write(buf[j])
                n[j] += 1
            last[j] = k
            got = True
            t = time.time()
    if time.time() - q > 10:
        q = time.time()
        print(time.strftime('%H:%M:%S'), 'pictures', n, 'missed', lost, '%.1f GB' % (out.tell() / 1e9), flush=True)
    if not got:
        time.sleep(0.004)
print('END pictures', n, 'missed', lost, flush=True)
