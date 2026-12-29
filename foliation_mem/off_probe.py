"""How far, and to which side, do the traces lie from the patches of the prediction?  python off_probe.py WORK ROOT '{}'
Signed distance along the patch normal, positive outward. The surface score counts a trace point only if a surface passes
within 3 voxels, so a one-sided offset would cost coverage that a shift along the normal could win back."""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
SRC = os.environ['SRC']
from foliation import io, scroll
sys.path.insert(0, SRC + '/bench')
import winding as W

work, root, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
me = json.load(open(work + '/region.json'))
s = scroll.Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work,
                  me['level'], slab=me['slab'], second=me.get('second'), log=lambda *a: print(*a, flush=True))
P, V, L = W.traces(root, s)
k = (P[:, 1:] >= 0).all(1) & (P[:, 1:] < s.shape[1:]).all(1)
P, V, L = P[k], V[k], L[k]
group = (L > 43).astype(int)
good = ~W.contradicting(P, V, group, s.slab)
i = np.random.default_rng(2).choice(np.nonzero(good)[0], min(int(v.get('n', 600000)), int(good.sum())), replace=False)
P, L, group = P[i].astype(np.float64), L[i], group[i]
at = (P[:, 0] // s.slab).astype(int)
H = np.full((len(P), 6), np.nan)
for k in np.unique(at):
    m = np.nonzero(at == k)[0]
    p, r = s.load('patches', k), s.load('relations', k)
    C, N, sg = p['C'], p['N'], np.asarray(r['sign'], np.float64)
    d, j = cKDTree(C).query(P[m], k=6, distance_upper_bound=12.0, workers=-1)
    f = np.isfinite(d)
    j = np.minimum(j, len(C) - 1)
    h = np.einsum('abc,abc->ab', P[m][:, None] - C[j], N[j]) * sg[j]
    h[~f] = np.nan
    H[m] = h
    print('slab', k, 'done', flush=True)
shifts = np.round(np.arange(-5, 5.01, 0.25), 2)


def cover(Hs, d):  # share of points with a patch plane within 3 voxels once the surface is moved d outward
    return float(np.mean(np.nanmin(np.abs(Hs - d), axis=1) < 3)) if len(Hs) else None


def best(Hs):
    c = [cover(Hs, d) for d in shifts]
    b = int(np.argmax(c))
    return float(shifts[b]), round(c[b], 4)


with np.errstate(all='ignore'):
    has = np.isfinite(H).any(1)
    near = np.where(has, np.nanargmin(np.abs(np.where(np.isfinite(H), H, 99)), axis=1), 0)
    h0 = H[np.arange(len(H)), near]
res = dict(points=len(P), no_patch_within_12=round(float(1 - has.mean()), 4),
           signed_quantiles={q: round(float(np.nanquantile(h0, q)), 2) for q in (.05, .25, .5, .75, .95)},
           mean=round(float(np.nanmean(h0)), 3), cover_no_shift=round(cover(H[has], 0) * has.mean(), 4),
           cover_by_shift={float(d): round(cover(H[has], d) * has.mean(), 4) for d in shifts[::2]}, best_shift=best(H[has]),
           histogram={int(a): int(c) for a, c in zip(*np.unique(np.clip(np.rint(h0[has]), -9, 9).astype(int), return_counts=True))})
for g in (0, 1):
    u = has & (group == g)
    res[f'group{g}'] = dict(points=int(u.sum()), median=round(float(np.nanmedian(h0[u])), 2), cover_no_shift=round(cover(H[u], 0), 4), best_shift=best(H[u]),
                            cover_at_other_groups_best=round(cover(H[u], best(H[has & (group == 1 - g)])[0]), 4))
res['by_trace'] = {int(t): dict(n=int((has & (L == t)).sum()), median=round(float(np.nanmedian(h0[has & (L == t)])), 2),
                                cover=round(cover(H[has & (L == t)], 0), 3), best=best(H[has & (L == t)])) for t in np.unique(L[has])}
res['by_slab'] = {int(k): dict(median=round(float(np.nanmedian(h0[has & (at == k)])), 2), cover=round(cover(H[has & (at == k)], 0), 3),
                               best=best(H[has & (at == k)])) for k in np.unique(at)}
print('OFFPROBE', json.dumps(res), flush=True)
json.dump(res, open(work + '/score.json', 'w'), indent=1)
