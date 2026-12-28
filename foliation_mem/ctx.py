"""Slabs LO..HI-1 of the whole-scroll data (full section) solved alone, scored on the points of the 19-slab piece:
python ctx.py WORK ROOT LO HI '{"b": 0.05}'"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from part_c import whole
from foliation import scroll
SRC = os.environ['SRC']
sys.path.insert(0, SRC + '/bench')
import winding as W

work, root, lo, hi, v = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), json.loads(sys.argv[5])
s = whole(work)
ks = range(lo, hi)
J = scroll.Joint(ks, lambda k: s.load('relations', k), lambda k: s.load('patches', k), folder=s.work)
print(f'{len(ks)} slabs, {J.n} groups of patches, {len(J.i)} relations', flush=True)
x, ok = J.solve(v.get('a', 1.0), v.get('b', 0.05), v.get('settle', 8000), lambda *a: print(*a, flush=True))
print('optimal', ok, flush=True)
q = J.sheets(x)
x = x - x.min()
for k in ks:
    g = J.at[k] + J.group[k]
    s.save(f'layers{k:03d}.npz', x=x[g].astype(np.int16), sheet=q[g].astype(np.int32))

# the piece bench/winding.py scores: its points, offsets and contradictions, unchanged
from foliation import io
c = scroll.Scroll(os.environ['P'], (3072, 2048, 1280), (4864, 2816, 3712), io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work + '/piece', hand=-1, log=None)
P, V, L = W.traces(root, c)
k = (P[:, 1:] >= 0).all(1) & (P[:, 1:] < c.shape[1:]).all(1)
P, V, L = P[k], V[k], L[k]
group = (L > 43).astype(int)
good = ~W.contradicting(P, V, group, c.slab)
F = P + np.asarray(c.origin, P.dtype)
Wd, sheet, near = W.Solved(s)(F)
at = (F[:, 0] // s.slab).astype(int)
ok = near & good
r = W.score(Wd, V, group, ok, at, sheet)
r['points'] = int(ok.sum())
for g in (0, 1):
    r[f'exact_group{g}'] = W.score(Wd, V, group, ok & (group == g), at)['exact']
r['variant'] = dict(v, lo=lo, hi=hi)
print('SCORE', json.dumps(r), flush=True)
json.dump(r, open(work + '/score.json', 'w'), indent=1)
