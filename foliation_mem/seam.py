"""The relations of slab k made again, in the patch numbering that the other parts kept: python seam.py WORK KEPT OUT K
Part 6m..6m+5 numbered its own copy of slab 6m+6, and that numbering is not the one the next part kept: the links across
the boundary 6m+5 | 6m+6 then point at other patches. Extract k-1..k+1 afresh, relate k, and move every index to the kept
patch with the same centre."""
import os, sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    from part_c import whole
    work, kept, out, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    s = whole(work)
    miss = s.missing
    s.missing = lambda kind: [j for j in miss(kind) if k - 1 <= j <= k + 1]
    s.extract()
    r = s.relate(k)
    where = {}
    for d in (-1, 0, 1):
        f = f'{kept}/patches{k + d:03d}.npz'
        if not os.path.exists(f):
            continue
        old, new = np.load(f), s.load('patches', k + d)
        dist, i = cKDTree(old['C']).query(new['C'], distance_upper_bound=0.5)
        i = np.where(np.isfinite(dist), i, -1)
        where[d] = i
        print(f'slab {k + d}: {len(old["C"])} kept, {len(new["C"])} fresh, same centre {np.mean(i >= 0):.4f}, same place in the list {np.mean(i == np.arange(len(i))):.4f}')
    assert 0 in where and 1 in where and min(np.mean(where[d] >= 0) for d in (0, 1)) > 0.98, 'the fresh patches are not the kept ones'
    print('keys', {e: v.shape for e, v in r.items()})
    assert set(r) == {'ci', 'cj', 'cik', 'cjk', 'cd', 'cw', 'bridge', 'si', 'sj', 'sik', 'sjk', 'sc', 'sw', 'sd', 'turn', 'sign'}, set(r)
    for e in 'cs':
        ok = np.ones(len(r[e + 'i']), bool)
        ends = {}
        for a in 'ij':
            at, v = r[e + a + 'k'], r[e + a].astype(np.int64)
            to = np.full(len(v), -1, np.int64)
            for d in np.unique(at):
                m = at == d
                if int(d) in where:
                    w = where[int(d)]
                    u = m & (v >= 0) & (v < len(w))
                    to[u] = w[v[u]]
            ok &= to >= 0
            ends[a] = to
        print(f'{e}: {ok.sum()} of {len(ok)} links kept')
        n = len(ok)
        names = [x for x in r if (x.startswith(e) and x != 'sign') or (e == 'c' and x == 'bridge')]
        assert all(len(r[x]) == n for x in names), names
        for name in names:
            r[name] = (ends[name[1]].astype(r[name].dtype) if name[1:] in ('i', 'j') else r[name])[ok]
    m = len(np.load(f'{kept}/patches{k:03d}.npz')['C'])
    i = where[0]
    for name, fill in (('turn', 0), ('sign', 1)):
        v = np.full(m, fill, r[name].dtype)
        v[i[i >= 0]] = r[name][i >= 0]
        r[name] = v
    np.savez(f'{out}/relations{k:03d}.npz', **r)
