"""One variant of the 19-slab solve on saved patches and relations, scored like bench/winding.py: python var.py WORK ROOT '{"b": 0.1}'
Keys (all optional): a b settle | cwp swp (weights to this power) | bridge (factor on contacts across gaps)
gap [g, f] (stacking with a gap over g x the median gap weighted by f) | near [h, f] (the same below h x the median)
robust [alpha, rounds] (solve, weaken the relations the optimum violates to alpha of their weight, solve again)."""
import glob, json, os, sys
import numpy as np
SRC = os.environ['SRC']
from foliation import io, scroll  # ours (PYTHONPATH), before winding.py puts the original first
sys.path.insert(0, SRC + '/bench')
import winding as W

work, root, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
me = json.load(open(work + '/region.json'))
s = scroll.Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work,
                  me['level'], slab=me['slab'], second=me.get('second'), log=lambda *a: print(*a, flush=True))
load = s.load

def changed(kind, k):
    z = load(kind, k)
    if kind != 'relations':
        return z
    r = {n: z[n] for n in z.files}
    cw, sw, sd = r['cw'].astype(np.float32), r['sw'].astype(np.float32), r['sd'].astype(np.float32)
    cw, sw = cw ** np.float32(v.get('cwp', 1)), sw ** np.float32(v.get('swp', 1))
    cw[r['bridge']] *= np.float32(v.get('bridge', 1))
    m = np.median(sd) if len(sd) else 1
    if 'gap' in v:
        sw[sd > v['gap'][0] * m] *= np.float32(v['gap'][1])
    if 'near' in v:
        sw[sd < v['near'][0] * m] *= np.float32(v['near'][1])
    r['cw'], r['sw'] = cw, sw
    return r

s.load = changed
if 'robust' in v:
    once = scroll.Joint.solve
    def robust(J, a=1.0, b=0.05, settle=8000, log=None, state=None):
        alpha, rounds = v['robust']
        x, ok = once(J, a, b, settle, log)
        w0 = J.w.copy()
        for n in range(rounds):
            t = x[J.j] - x[J.i] - J.d
            bad = np.where(J.up, t < 0, t > 0)
            bad[:J.first] = t[:J.first] != 0
            J.w = np.where(bad, w0 * np.float32(alpha), w0).astype(w0.dtype)
            log(f'robust round {n + 1}: {int(bad.sum())} of {len(bad)} relations violated')
            x, ok = once(J, a, b, settle, log)
        J.w = w0
        return x, ok
    scroll.Joint.solve = robust

for f in glob.glob(work + '/layers*.npz') + glob.glob(work + '/state.npz*'):
    os.remove(f)
s.solve(v.get('a', 1.0), v.get('b', 0.05), v.get('settle', 8000))
s.load = load

P, V, L = W.traces(root, s)
k = (P[:, 1:] >= 0).all(1) & (P[:, 1:] < s.shape[1:]).all(1)
P, V, L = P[k], V[k], L[k]
group = (L > 43).astype(int)
good = ~W.contradicting(P, V, group, s.slab)
Wd, sheet, near = W.Solved(s)(P)
at = (P[:, 0] // s.slab).astype(int)
ok = near & good
r = W.score(Wd, V, group, ok, at, sheet)
r['points'] = int(ok.sum())
for g in (0, 1):  # the two groups of traces apart: choose on one, confirm on the other
    r[f'exact_group{g}'] = W.score(Wd, V, group, ok & (group == g), at)['exact']
r['variant'] = v
if v.get('dump'):  # where the errors are: a sample of the points with their error
    e = np.rint(Wd - V).astype(int)
    for g in (0, 1):
        u, c = np.unique(e[ok & (group == g)], return_counts=True)
        e[group == g] -= u[c.argmax()]
    i = np.random.default_rng(0).choice(np.nonzero(ok)[0], 600000, replace=False)
    Q = P[i]
    ax = s.axis
    cen = np.array([ax.centre(z + s.origin[0]) - s.origin for z in Q[::1000, 0]]) if hasattr(ax, 'centre') else None
    np.savez_compressed(work + '/points.npz', P=Q.astype(np.float32), e=e[i].astype(np.int8), L=L[i].astype(np.int16), turn=ax.turn(Q).astype(np.float32), sheet=sheet[i].astype(np.int32), V=V[i].astype(np.float32))
print('SCORE', json.dumps(r), flush=True)
json.dump(r, open(work + '/score.json', 'w'), indent=1)
