"""Links across each boundary between slabs k and k+1: how much there is, and how much of it the solved count honours."""
import json, sys
import numpy as np

work = sys.argv[1]
n = 1 + max(int(f[9:12]) for f in __import__('os').listdir(work) if f.startswith('relations'))
x = {k: np.load(f'{work}/layers{k:03d}.npz')['x'].astype(np.int64) for k in range(n)}
tot = {}
for k in range(n):
    r = np.load(f'{work}/relations{k:03d}.npz')
    for e, d, w in (('c', 'cd', 'cw'), ('s', 'sc', 'sw')):
        i, j, ik, jk = (r[e + a] for a in ('i', 'j', 'ik', 'jk'))
        D, Wt = r[d].astype(np.int64) + (e == 's'), r[w].astype(np.float64)
        for a in np.unique(ik):
            for b in np.unique(jk):
                if a == b:
                    continue
                m = (ik == a) & (jk == b)
                lo = k + int(min(a, b))
                ka, kb = k + int(a), k + int(b)
                if ka < 0 or kb < 0 or ka >= n or kb >= n:
                    continue
                u = (i[m] >= 0) & (i[m] < len(x[ka])) & (j[m] >= 0) & (j[m] < len(x[kb]))
                dx = x[kb][j[m][u]] - x[ka][i[m][u]]
                t = tot.setdefault((lo, e, k), np.zeros(5))
                t += [Wt[m].sum(), Wt[m][u].sum(), Wt[m][u][dx == D[m][u]].sum(), Wt[m][u][dx == -D[m][u]].sum(), m.sum() - u.sum()]
for key in sorted(tot):
    w, inside, plus, minus, bad = tot[key]
    print(json.dumps(dict(boundary=key[0], kind={'c': 'contact', 's': 'stack'}[key[1]], found_by=key[2], weight=round(float(w)),
                          honoured=round(float(plus / max(inside, 1)), 3), honoured_minus=round(float(minus / max(inside, 1)), 3), bad_index=int(bad))))
