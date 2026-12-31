"""Reads a recording of the three cameras (.raw3)."""

import json

import numpy as np


def rec3(f):
    """-> header, per camera a list of dict(nc, nd frame numbers, tc, td times in ms, color, depth)"""
    mm = np.memmap(f, mode='r', dtype='u1')
    h = json.loads(bytes(mm[:8192]))
    o = 8192
    C = [[] for _ in h['cams']]
    while o + 48 <= len(mm):
        j, nc, nd = np.frombuffer(mm[o : o + 24], '<i8')
        tc, td, th = np.frombuffer(mm[o + 24 : o + 48], '<f8')
        w, g = h['cams'][j]['W'], h['cams'][j]['H']
        a = o + 48
        b = a + w * g * 3
        e = b + w * g * 2
        if e > len(mm):
            break
        C[j].append(
            dict(
                nc=int(nc),
                nd=int(nd),
                tc=tc,
                td=td,
                color=mm[a:b].reshape(g, w, 3),
                depth=mm[b:e].view('<u2').reshape(g, w),
            )
        )
        o = e
    return h, C
