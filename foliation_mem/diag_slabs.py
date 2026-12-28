"""For each slab of the solved work folder: which whole-number offset fits the hand traces best, and how many points it gets right.
Tells a count that slips between slabs (high share at the slab's own offset) from a wrong order inside a slab (low share)."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.environ['SRC'], 'bench'))
import winding as W
from foliation import io
from foliation.scroll import Scroll

work = sys.argv[1]
me = json.load(open(work + '/region.json'))
s = Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(os.path.join(W.HERE, 'PHerc0139_axis_9um.json')),
           work, me['level'], slab=me['slab'], second=me.get('second'), log=None)
P, V, L = W.traces('data', s)
k = (P[:, 1:] >= 0).all(1) & (P[:, 1:] < s.shape[1:]).all(1)
P, V, L = P[k], V[k], L[k]
group = (L > 43).astype(int)
good = ~W.contradicting(P, V, group, s.slab)
X, _, near = W.Solved(s)(P)
ok = near & good
e, g, at = np.rint(X - V).astype(int)[ok], group[ok], (P[:, 0] // s.slab).astype(int)[ok]
whole = {q: int(np.bincount(e[g == q] - e.min()).argmax() + e.min()) for q in np.unique(g)}
print('one offset per group (as scored):', whole)
rows = []
for q in np.unique(g):
    for a in np.unique(at[g == q]):
        v = e[(g == q) & (at == a)] - whole[q]
        u, c = np.unique(v, return_counts=True)
        o = c.argsort()[::-1][:3]
        r = dict(group=int(q), slab=int(a), points=len(v), as_scored=round(float(np.mean(v == 0)), 3),
                 best=[[int(u[i]), round(float(c[i] / len(v)), 3)] for i in o])
        rows.append(r)
        print(json.dumps(r))
n = sum(r['points'] for r in rows)
best = sum(r['points'] * r['best'][0][1] for r in rows) / n
print('exact as scored %.3f, with the best offset in each slab %.3f' % (sum(r['points'] * r['as_scored'] for r in rows) / n, best))
json.dump(dict(rows=rows, best_per_slab_exact=best), open('diag.json', 'w'), indent=1)
