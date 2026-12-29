"""More evidence about stacking links: the gap against the local spacing of wraps, and closed loops through other links."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def pitch(mid, sd, near=64, cell=16.0, seed=0):
    """Local median gap at each link: median of the `near` closest links (of a sample), looked up once per cell."""
    if not len(sd):
        return np.ones(0)
    pick = np.random.default_rng(seed).permutation(len(sd))[:300000]
    tree = cKDTree(mid[pick])
    q = np.floor(mid / cell).astype(np.int64)
    u, to = np.unique(q, axis=0, return_inverse=True)
    near = min(near, len(pick))
    out = np.zeros(len(u))
    for a in range(0, len(u), 100000):
        i = tree.query((u[a:a + 100000] + 0.5) * cell, k=near, workers=-1)[1].reshape(-1, near)
        out[a:a + 100000] = np.median(sd[pick][i], axis=1)
    return np.maximum(out[to.ravel()], 1e-3)


class Loops:
    """Paths from i to j that avoid the link itself: how many, and the mean step they give less the step of the link.
    A: contact matrices by step (Clf.rows), I, J, want: all stacking links."""
    def __init__(s, A, n, I, J, want, ok):
        s.B = (A[-1] + A[0] + A[1]).tocsr()
        s.Bv = (A[1] - A[-1]).tocsr()
        i, j, w = I[ok], J[ok], want[ok].astype(np.float32)
        ii, jj = np.r_[i, j], np.r_[j, i]
        s.S = sparse.csr_matrix((np.ones(len(ii), np.float32), (ii, jj)), (n, n))
        s.Sv = sparse.csr_matrix((np.r_[w, -w], (ii, jj)), (n, n))

    def features(s, I, J, want):
        dot = lambda P, Q: np.asarray(P.multiply(Q).sum(1)).ravel()
        out = []
        for a in range(0, len(I), 100000):
            i, j, w = I[a:a + 100000], J[a:a + 100000], want[a:a + 100000]
            Bi, Bvi, Bj, Bvj, Si, Svi, Sj, Svj = s.B[i], s.Bv[i], s.B[j], s.Bv[j], s.S[i], s.Sv[i], s.S[j], s.Sv[j]
            cols = []
            BS, BSv = Bi @ s.S, Bvi @ s.S + Bi @ s.Sv
            for n, t in ((dot(Si, Bj) + dot(Bi, Sj), dot(Svi, Bj) - dot(Si, Bvj) + dot(Bvi, Sj) - dot(Bi, Svj)),  # one stacking, one contact
                         (dot(Bi, Bj), dot(Bvi, Bj) - dot(Bi, Bvj)),  # two contacts
                         (dot(Si, Sj), dot(Svi, Sj) - dot(Si, Svj)),  # two stackings: something lies between or beside
                         (dot(BS, Bj), dot(BSv, Bj) - dot(BS, Bvj))):  # contact, stacking, contact
                cols += [n, np.where(n > 0, t / np.maximum(n, 1) - w, np.nan)]
            out.append(np.column_stack(cols))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 8), np.float32)


wrap = lambda a: (a + 0.5) % 1 - 0.5


def _surf(s, k):
    """Level-set vertices of slab k (surface file) and the turn number of each."""
    d = np.load(s.file(f'surface{k:03d}.npz'))
    V = d['V']
    return d, V, int(d['first']) + np.searchsorted(d['vat'], np.arange(len(V)), side='right') - 1


def _surfels(s, k, pad=24):
    """Used patches around slab k: centre, normal, turn of the centre, number."""
    C, N, tn, x = [], [], [], []
    for j in range(max(k - 1, 0), min(k + 2, s.n)):
        p, l, r = s.load('patches', j), s.load('layers', j), s.load('relations', j)
        if not len(l['use']):
            continue
        c = p['C']
        u = l['use'] & (c[:, 0] >= s.slab * k - pad) & (c[:, 0] < s.slab * (k + 1) + pad)
        C.append(c[u]); N.append(p['N'][u]); tn.append(r['turn'][u].astype(np.float64)); x.append(l['x'][u].astype(np.float64))
    return [np.concatenate(v) for v in (C, N, tn, x)] if C else None


def snap(s, k, reach=9.0, off=6.0):
    """Moves every level-set vertex of slab k onto the plane of the nearest patch of its own wrap (along that patch's normal).
    The field is smooth; the patches are where the prediction's ridge is."""
    d, V, L = _surf(s, k)
    q = _surfels(s, k)
    if not len(V) or q is None:
        return 0, 0, 0.0
    C, N, tn, x = q
    tree = cKDTree(C)
    out, moved, total = V.copy(), 0, 0.0
    for a in range(0, len(V), 1000000):
        v = V[a:a + 1000000].astype(np.float64)
        tv = s.axis.turn(v).astype(np.float64)
        dd, i = tree.query(v, k=6, distance_upper_bound=reach, workers=-1)
        i = np.minimum(i, len(C) - 1)
        h = np.einsum('abc,abc->ab', v[:, None] - C[i], N[i])
        same = np.isfinite(dd) & (np.abs(x[i] + tn[i] + wrap(tv[:, None] - tn[i]) - (L[a:a + 1000000] + tv)[:, None]) < 0.25)
        ah = np.where(same, np.abs(h), 99.0)
        b, r = ah.argmin(1), np.arange(len(v))
        ok = ah[r, b] < off
        out[a:a + 1000000][ok] = (v[ok] - h[r, b][ok, None] * N[i[r, b]][ok]).astype(out.dtype)
        moved += int(ok.sum())
        total += float(ah[r, b][ok].sum())
    new = {n: d[n] for n in d.files}
    new['V'] = out
    s.save(f'surface{k:03d}.npz', **new)
    return moved, len(V), round(total / max(moved, 1), 3)


def _tri_dist(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = np.linalg.norm(n, axis=1) + 1e-12
    dn = np.einsum('ij,ij->i', ap, n) / nn
    q = ap - (dn / nn)[:, None] * n
    d00, d01, d11, d20, d21 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1), (q * ab).sum(1), (q * ac).sum(1)
    den = d00 * d11 - d01 * d01 + 1e-12
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den

    def seg(x, y):
        xy = y - x
        t = np.clip(((p - x) * xy).sum(1) / ((xy * xy).sum(1) + 1e-12), 0, 1)
        return np.linalg.norm(p - x - t[:, None] * xy, axis=1)

    return np.where((v >= 0) & (w >= 0) & (v + w <= 1), np.abs(dn), np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a)))


def stages(s, P, Vt, group, n=300000):
    """Where trace points lose their surface: A the nearest patch, B the level set of the field, C its supported part.
    Distances in voxels; a point is covered within 3."""
    i = np.random.default_rng(1).choice(len(P), min(n, len(P)), replace=False)
    P, Vt, group = P[i].astype(np.float64), Vt[i], group[i]
    at = (P[:, 0] // s.slab).astype(int)
    tP = s.axis.turn(P).astype(np.float64)
    K = len(P)
    h, use, WA = np.full(K, 99.0), np.zeros(K, bool), np.zeros(K)
    D, Wd = {e: np.full(K, 99.0) for e in 'BC'}, {e: np.zeros(K) for e in 'BC'}
    for k in np.unique(at):
        m = np.nonzero(at == k)[0]
        Q = P[m]
        p, l, r = s.load('patches', k), s.load('layers', k), s.load('relations', k)
        C, N, tn = p['C'], p['N'], r['turn'].astype(np.float64)
        dd, j = cKDTree(C).query(Q, k=4, distance_upper_bound=9.0, workers=-1)
        j = np.minimum(j, len(C) - 1)
        hh = np.abs(np.einsum('abc,abc->ab', Q[:, None] - C[j], N[j]))
        hh[~np.isfinite(dd)] = 99
        b, q = hh.argmin(1), np.arange(len(m))
        j = j[q, b]
        h[m] = hh[q, b]
        use[m] = l['use'][j] if len(l['use']) else False
        WA[m] = l['x'][j] + tn[j] + wrap(tP[m] - tn[j])
        Vs, Ts, oks, Ls, base = [], [], [], [], 0
        for jj in range(max(k - 1, 0), min(k + 2, s.n)):
            d, V, L = _surf(s, jj)
            if not len(V):
                continue
            T = d['T'].astype(np.int64)
            z = V[T[:, 0], 0]
            Ts.append(T[(z >= s.slab * k - 24) & (z < s.slab * (k + 1) + 24)] + base)
            Vs.append(V); oks.append(d['ok']); Ls.append(L)
            base += len(V)
        if not Ts:
            continue
        V, okv, L, T = np.concatenate(Vs), np.concatenate(oks), np.concatenate(Ls), np.concatenate(Ts)
        del Vs, Ts, oks, Ls
        cen = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3
        for e, sel in (('B', None), ('C', (okv[T] > 0.5).all(1))):
            t, c = (T, cen) if sel is None else (T[sel], cen[sel])
            if not len(t):
                continue
            dd, j = cKDTree(c).query(Q, k=8, distance_upper_bound=20.0, workers=-1)
            best, bw = np.full(len(m), 99.0), np.zeros(len(m))
            for col in range(8):
                f = np.nonzero(np.isfinite(dd[:, col]))[0]
                if not len(f):
                    continue
                tt = t[j[f, col]]
                va = V[tt[:, 0]].astype(np.float64)
                dist = _tri_dist(Q[f], va, V[tt[:, 1]].astype(np.float64), V[tt[:, 2]].astype(np.float64))
                ta = s.axis.turn(va).astype(np.float64)
                w = L[tt[:, 0]] + ta + wrap(tP[m][f] - ta)
                g = dist < best[f]
                best[f[g]], bw[f[g]] = dist[g], w[g]
            D[e][m], Wd[e][m] = best, bw
        del V, T, cen
        print('stages slab', k, 'done', flush=True)

    def err(W, ok):  # error in turns, the commonest error of each group taken off
        e = np.rint(W - Vt).astype(int)
        for g in (0, 1):
            u, c = np.unique(e[ok & (group == g)], return_counts=True)
            if len(u):
                e[group == g] -= u[c.argmax()]
        return e

    share = lambda a: round(float(np.mean(a)), 4) if len(a) else None
    near = h < 3
    eA = err(WA, near)
    out = dict(points=K, A=dict(near=share(near), offset_within={t: share(h < t) for t in (1, 2, 3, 4, 6)}, used=share(use[near]),
                                right=share(eA[near] == 0), right_used=share(eA[near & use] == 0)))
    for e in 'BC':
        cov = D[e] <= 3
        ee = err(Wd[e], cov)
        out[e] = dict(within={t: share(D[e] <= t) for t in (1, 2, 3, 4, 6, 8, 12, 19)}, right_of_covered=share(ee[cov] == 0),
                      of_all=share(cov & (ee == 0)), covered_where_patch_right=share(cov[near & (eA == 0)]),
                      covered_where_patch_wrong=share(cov[near & (eA != 0)]), covered_where_patch_unused=share(cov[near & ~use]),
                      by_slab=[share(cov[at == k]) for k in np.unique(at)])
        miss = near & ~cov
        out[e]['missed'] = dict(share=share(miss), patch_used=share(use[miss]), patch_right=share(eA[miss] == 0),
                                level_set_within_8=share(D[e][miss] <= 8), nothing_within_19=share(D[e][miss] > 19))
    return out
