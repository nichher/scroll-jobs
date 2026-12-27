"""Weighted relations of one slab in little memory: the same numbers as Block and graph.assemble of SpiraFolia, to the last bit.

Ours (written by an AI, Claude, for Nicholas Hernandez), derived from scroll.py and graph.py of SpiraFolia (MIT, see LICENSE). Differences:
one column of one slab in memory at a time while the block is read; raw relations stay in the narrow types of the file; the heap that
signs the normals holds every patch once (12 bytes) instead of every relation (16 bytes and more); products of normals are computed
where they are needed, in the order of additions numpy uses; everything else runs in pieces of a million relations."""

import numba as nb
import numpy as np

from . import graph

PART = 1 << 20


@nb.njit(inline='always')
def _dot(A, B, i, j):  # numpy's einsum adds three products in this order
    return (A[i, 0] * B[j, 0] + A[i, 2] * B[j, 2]) + A[i, 1] * B[j, 1]


@nb.njit(cache=True)
def _order(i, j, n, m):
    """The first n relations sorted by (i, j), equal ones in their old order. Returns order, row starts, number of different pairs."""
    ptr = np.zeros(m + 1, np.int64)
    for e in range(n):
        ptr[i[e] + 1] += 1
    for v in range(m):
        ptr[v + 1] += ptr[v]
    pos = ptr[:-1].copy()
    o = np.empty(n, np.int32)
    for e in range(n):
        o[pos[i[e]]] = e
        pos[i[e]] += 1
    u = 0
    for v in range(m):
        s, t = ptr[v], ptr[v + 1]
        if t - s > 40:
            o[s:t] = o[s:t][np.argsort(j[o[s:t]], kind='mergesort')]
        else:
            for k in range(s + 1, t):
                x = o[k]
                q = k - 1
                while q >= s and j[o[q]] > j[x]:
                    o[q + 1] = o[q]
                    q -= 1
                o[q + 1] = x
        for k in range(s, t):
            u += k == s or j[o[k]] != j[o[k - 1]]
    return o, u


@nb.njit(cache=True)
def _sum(i, j, w, div, x, o, I, J, W, X):
    u = -1
    for k in range(len(o)):
        e = o[k]
        if k == 0 or i[e] != I[u] or j[e] != J[u]:
            u += 1
            I[u], J[u], W[u] = i[e], j[e], 0.0
            if len(x):
                X[u] = 0.0
        v = w[e] / div
        W[u] += v
        if len(x):
            X[u] += x[e] * v
    if len(x):
        for k in range(u + 1):
            X[k] /= max(W[k], 1e-12)


def aggregate(i, j, n, m, w, div=1.0, x=np.zeros(0, np.float32)):
    """Parallel relations summed, ordered by (i, j): i, j, sum of w / div, mean of x."""
    if n > 2**31 - 1:
        raise OverflowError('more than 2^31 relations in one block')
    o, u = _order(i, j, n, m)
    I, J, W, X = np.empty(u, np.int32), np.empty(u, np.int32), np.empty(u), np.empty(u if len(x) else 0)
    _sum(i, j, w, float(div), x, o, I, J, W, X)
    return I, J, W, X


@nb.njit(cache=True)
def _ascending(i, j):
    for e in range(len(i)):
        if i[e] > j[e]:
            i[e], j[e] = j[e], i[e]


@nb.njit(cache=True)
def _neighbours(m, ci, cj):
    ptr = np.zeros(m + 1, np.int64)
    for e in range(len(ci)):
        ptr[ci[e] + 1] += 1
        ptr[cj[e] + 1] += 1
    for v in range(m):
        ptr[v + 1] += ptr[v]
    pos = ptr[:-1].copy()
    nbr = np.empty(ptr[m], np.int32)
    for e in range(len(ci)):
        a, b = ci[e], cj[e]
        nbr[pos[a]] = b
        pos[a] += 1
        nbr[pos[b]] = a
        pos[b] += 1
    return ptr, nbr


@nb.njit(cache=True)
def _signed_neighbours(m, ci, cj, hi, hj, out):
    """Touching patches as they are, patches met by a probe as -1 - number; not across the axis."""
    ptr = np.zeros(m + 1, np.int64)
    for e in range(len(ci)):
        ptr[ci[e] + 1] += 1
        ptr[cj[e] + 1] += 1
    for e in range(len(hi)):
        a, b = hi[e], hj[e]
        if out[a, 0] * out[b, 0] + out[a, 1] * out[b, 1] > 0:
            ptr[a + 1] += 1
            ptr[b + 1] += 1
    for v in range(m):
        ptr[v + 1] += ptr[v]
    pos = ptr[:-1].copy()
    nbr = np.empty(ptr[m], np.int32)
    for e in range(len(ci)):
        a, b = ci[e], cj[e]
        nbr[pos[a]] = b
        pos[a] += 1
        nbr[pos[b]] = a
        pos[b] += 1
    for e in range(len(hi)):
        a, b = hi[e], hj[e]
        if out[a, 0] * out[b, 0] + out[a, 1] * out[b, 1] > 0:
            nbr[pos[a]] = -1 - b
            pos[a] += 1
            nbr[pos[b]] = -1 - a
            pos[b] += 1
    return ptr, nbr


@nb.njit(inline='always')
def _less(a, b, key, bit):
    return key[a] < key[b] or (key[a] == key[b] and (a < b or (a == b and bit[a] < bit[b])))


@nb.njit(cache=True)
def _up(h, at, k, key, bit):
    v = h[k]
    while k > 0:
        p = (k - 1) >> 1
        if not _less(v, h[p], key, bit):
            break
        h[k] = h[p]
        at[h[k]] = k
        k = p
    h[k] = v
    at[v] = k


@nb.njit(cache=True)
def _down(h, at, k, n, key, bit):
    v = h[k]
    while True:
        c = 2 * k + 1
        if c >= n:
            break
        if c + 1 < n and _less(h[c + 1], h[c], key, bit):
            c += 1
        if not _less(h[c], v, key, bit):
            break
        h[k] = h[c]
        at[h[k]] = k
        k = c
    h[k] = v
    at[v] = k


@nb.njit(cache=True)
def _orient(m, ptr, nbr, N, radial, CLEAR):
    """graph._orient with an axis. A patch is signed by the best of all claims made on it so far, so only its best claim is kept."""
    s = np.zeros(m, np.int8)
    key, bit = np.empty(m), np.empty(m, np.bool_)
    h, at = np.empty(m, np.int32), np.empty(m, np.int32)
    for v in range(m):
        a = abs(radial[v])
        key[v] = -0.9 * a - (2.0 if a > CLEAR else 0.0)
        bit[v] = radial[v] > 0
        h[v] = at[v] = v
    for k in range(m // 2 - 1, -1, -1):
        _down(h, at, k, m, key, bit)
    n = m
    while n:
        v = h[0]
        n -= 1
        if n:
            h[0] = h[n]
            at[h[0]] = 0
            _down(h, at, 0, n, key, bit)
        s[v] = 1 if bit[v] else -1
        for e in range(ptr[v], ptr[v + 1]):
            u = nbr[e]
            f = 1.0
            if u < 0:
                u, f = -1 - u, 0.8
            if s[u] == 0:
                w = _dot(N, N, v, u) * f
                b = w * s[v] > 0
                if -abs(w) < key[u] or (-abs(w) == key[u] and b < bit[u]):
                    key[u], bit[u] = -abs(w), b
                    _up(h, at, at[u], key, bit)
    return s


@nb.njit(cache=True)
def _stack(hi, hj, hs, hn, hd, N, sign):
    """Votes -> `j lies on the outer side of i`; those whose two sides disagree are dropped. In place, returns how many stay."""
    n = 0
    for e in range(len(hi)):
        a, b = hi[e], hj[e]
        if _dot(N, N, a, b) * sign[a] * sign[b] > 0:
            if not hs[e] * sign[a] > 0:
                a, b = b, a
            hi[n], hj[n], hn[n], hd[n] = a, b, hn[e], hd[e]
            n += 1
    return n


class Block:
    """The patches in a box of slab k and in a margin around it, with all raw relations among them, in the types of the file."""

    def __init__(s, load, k, n, lo, hi, margin, cell):
        ks = [j for j in (k - 1, k, k + 1) if 0 <= j < n]
        s.m, s.slab, s.idx, s.cell = 0, [], [], cell
        new, size, C, N, cnt, other = {}, {}, [], [], [], []
        for j in ks:
            f = load(j)
            c = f['C']
            u = np.nonzero(((c >= np.asarray(lo) - margin) & (c < np.asarray(hi) + margin)).all(1))[0]
            C.append(c[u])
            size[j] = len(c)
            del c
            N.append(f['N'][u])
            cnt.append(f['cnt'][u])
            other.append(f['other'][u] > 0 if 'other' in f.files else np.zeros(len(u), bool))
            new[j] = np.full(size[j], -1, np.int32)
            new[j][u] = np.arange(s.m, s.m + len(u), dtype=np.int32)
            s.m += len(u)
            s.slab.append(np.full(len(u), j - k, np.int8))
            s.idx.append(u.astype(np.int32))
        s.other = np.concatenate(other)
        if not all('other' in load(j).files for j in ks):
            s.other[:] = False
        s.C, s.N, s.cnt = (np.concatenate(v).astype(np.float64) for v in (C, N, cnt))
        s.slab, s.idx = np.concatenate(s.slab), np.concatenate(s.idx)
        s.own = (s.slab == 0) & ((s.C >= lo) & (s.C < hi))[:, 1:].all(1)
        del C, N, cnt, other
        cont, hits = [], []
        for j in ks:
            f = load(j)
            e = f['ext']
            g = np.full(len(e), -1, np.int32)  # partners outside slab j are stored by key
            for l in (j - 1, j + 1):
                if size.get(l):
                    key = load(l)['key']
                    p = np.minimum(np.searchsorted(key, e), len(key) - 1)
                    q = key[p] == e
                    g[q] = new[l][p[q]]
                    del key, p, q
            a = np.r_[new[j], g]
            for out, (u, v), rest in ((cont, ('ci', 'cj'), ('cn',)), (hits, ('hi', 'hj'), ('hs', 'hn', 'hd'))):
                u, v = a[f[u]], a[f[v]]
                q = (u >= 0) & (v >= 0)
                out.append([u[q], v[q]])
                del u, v
                for r in rest:
                    out[-1].append(f[r][q])
        s.cont, s.hits = (
            [np.concatenate([_give(v, c) for v in o]) for c in range(len(o[0]))]
            for o in (cont, hits)
        )


def _give(v, c):
    a, v[c] = v[c], None
    return a


def gap_edges(s, ptr, nbr, reach, tol=1.5, cos_min=0.85, min_open=1.9):
    """graph.gap_edges, with the candidate pairs judged in pieces."""
    from scipy.spatial import cKDTree

    gap, mid = graph._open_side(s.m, s.C, s.N, ptr, nbr)
    b = np.nonzero((gap > min_open) & (s.cnt >= s.cell))[0].astype(np.int32)
    pr = cKDTree(s.C[b]).query_pairs(reach, output_type='ndarray')
    out = []
    for at in range(0, len(pr), PART):
        i, j = b[pr[at : at + PART, 0]], b[pr[at : at + PART, 1]]
        D = s.C[j] - s.C[i]
        L = np.linalg.norm(D, axis=1)
        nn = np.einsum('ij,ij->i', s.N[i], s.N[j])
        g = np.sign(nn)
        off = np.abs(np.einsum('ij,ij->i', s.N[i] + g[:, None] * s.N[j], D)) / 2  # curvature cancels
        one = np.maximum(np.abs(np.einsum('ij,ij->i', s.N[i], D)), np.abs(np.einsum('ij,ij->i', s.N[j], D)))
        face = lambda a, d: (gap[a] > 6.2) | (np.einsum('ij,ij->i', mid[a], d) > 0.5 * L)
        k = (np.abs(nn) > cos_min) & (off < 2 * tol) & (one < 0.45 * L) & (L > s.cell) & face(i, D) & face(j, -D)
        w = np.exp(-0.5 * (off[k] / tol) ** 2) * np.exp(-L[k] / reach) * np.abs(nn[k])
        out.append((i[k], j[k], w))
    if not out:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0)
    return tuple(np.concatenate(v) for v in zip(*out))


def relations(b, ax, reach, second, probes=6, sigma_off=1.0, w_gap=0.5, core=6.0):
    """graph.assemble with an axis, and of its result what slab and box of `b` own, as it goes to the file. Uses up b.cont and b.hits."""
    m = b.m
    ci, cj, cn = b.cont
    hi, hj, hs, hn, hd = b.hits
    b.cont = b.hits = None
    _ascending(ci, cj)
    ci, cj, cn, _ = aggregate(ci, cj, len(ci), m, cn)
    ptr, nbr = _neighbours(m, ci, cj)
    gi, gj, gw = gap_edges(b, ptr, nbr, reach)
    del ptr, nbr
    out = ax.offset(b.C)
    rad = np.sqrt(out[:, 0] * out[:, 0] + out[:, 1] * out[:, 1])
    radial = (out[:, 1] * b.N[:, 2] + out[:, 0] * b.N[:, 1]) / np.maximum(rad, 1e-6)
    ptr, nbr = _signed_neighbours(m, ci, cj, hi, hj, out)
    del out
    sign = _orient(m, ptr, nbr, b.N, radial, graph.CLEAR)
    del ptr, nbr, radial
    n = _stack(hi, hj, hs, hn, hd, b.N, sign)
    del hs
    si, sj, sw, sd = aggregate(hi, hj, n, m, hn, probes, hd)
    del hi, hj, hn, hd
    turn = ax.turn(b.C)
    near = lambda i, j: (np.abs(((turn[j] - turn[i]) + 0.5) % 1 - 0.5) < 0.25) & (rad[i] > core) & (rad[j] > core)
    jump = lambda i, j: -np.rint(turn[j] - turn[i]).astype(np.int8)
    mine = lambda i, j: b.own[np.minimum(i, j)]  # the end with the lower number owns the relation
    ends = lambda e, i, j: {
        **{e + q: b.idx[v] for q, v in (('i', i), ('j', j))},
        **{e + q + 'k': b.slab[v] for q, v in (('i', i), ('j', j))},
    }
    parts = []
    for at in range(0, len(ci), PART):
        i, j = ci[at : at + PART], cj[at : at + PART]
        ni = np.einsum('ij,ij->i', b.N[i], b.N[j])
        D = b.C[j] - b.C[i]
        off = np.abs(np.einsum('ij,ij->i', b.N[i] + np.sign(ni)[:, None] * b.N[j], D)) / 2
        cw = np.minimum(cn[at : at + PART] / (1.5 * b.cell), 1.5) * np.exp(-0.5 * (off / sigma_off) ** 2) * np.abs(ni)
        k = (cw > 1e-3) & near(i, j) & mine(i, j)
        i, j = i[k], j[k]
        parts.append(dict(cw=cw[k].astype(np.float32), cd=jump(i, j), bridge=np.zeros(len(i), bool), **ends('c', i, j)))
    del ci, cj, cn
    for at in range(0, max(len(gi), 1), PART):  # at least once, for the types
        i, j = gi[at : at + PART], gj[at : at + PART]
        k = near(i, j) & mine(i, j)
        i, j = i[k], j[k]
        w = (w_gap * gw[at : at + PART][k]).astype(np.float32)
        parts.append(dict(cw=w, cd=jump(i, j), bridge=np.ones(len(i), bool), **ends('c', i, j)))
    del gi, gj, gw
    d = {e: np.concatenate([_give(p, e) for p in parts]) for e in list(parts[0])}
    parts = []
    for at in range(0, max(len(si), 1), PART):
        i, j = si[at : at + PART], sj[at : at + PART]
        k = near(i, j) & mine(i, j)
        i, j = i[k], j[k]
        w = np.where(b.other[i] | b.other[j], second, 1.0) * sw[at : at + PART][k]
        parts.append(dict(sw=w.astype(np.float32), sd=sd[at : at + PART][k].astype(np.float32), sc=jump(i, j), **ends('s', i, j)))
    del si, sj, sw, sd
    d.update({e: np.concatenate([_give(p, e) for p in parts]) for e in list(parts[0])})
    return d, turn, sign
