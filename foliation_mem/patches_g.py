"""Patches of some slabs of PHerc1447 (no axis needed): python patches_g.py WORK FIRST LAST"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from functools import partial
import numpy as np
from foliation.scroll import Scroll
from foliation.io import _axis_at
if __name__ == '__main__':
    s = Scroll('https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr', (0, 0, 0), (24297, 8343, 8343), partial(_axis_at, np.array([[0., 4171, 4171]])), sys.argv[1], workers=4)
    a, b = int(sys.argv[2]), int(sys.argv[3]); miss = s.missing
    s.missing = lambda kind: [k for k in miss(kind) if a <= k <= b]
    s.extract()
