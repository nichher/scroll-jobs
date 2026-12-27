"""The numbering problem in few bytes: about 40 per relation in the largest cut, instead of about 200.

Ours (written by an AI, Claude, for Nicholas Hernandez); it replaces the inner parts of solve.py and mincut.py of SpiraFolia
(MIT, Copyright of its author, see LICENSE) and returns the same numbers.

Per relation: i, j int32, kink d int8, slopes lo and hi and the flow phi in int32. Every narrow type is checked before it is
used and falls back to a wider one; sums over nodes and energies are always int64. The residual graph is not stored: what is
left of relation e is hi - phi from i to j and lo + phi back, so pushing flow only changes phi. A relation away from its kink is
saturated both ways and takes no part in a cut, so only those on the kink get arcs.

Why the result cannot differ: the set moved by a cut is {nodes that can still reach the sink} after a maximum preflow, and that set
is the same for every maximum preflow. Order and storage of the arcs change the time only."""

import numba as nb
import numpy as np
from scipy.sparse import csr_matrix

I32 = 2**31 - 1


def narrow(a, *types):
    """`a` in the first of the types that holds all its values."""
    lo, hi = (int(a.min()), int(a.max())) if len(a) else (0, 0)
    for t in types:
        if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
            return a.astype(t, copy=False)
    raise OverflowError(f'{lo} .. {hi} fits none of {types}')


@nb.njit(cache=True)
def largest(lo, hi):
    m = 0
    for e in range(len(lo)):
        m = max(m, np.int64(lo[e]) + np.int64(hi[e]))
    return m


@nb.njit(cache=True)
def energy(i, j, d, lo, hi, x):
    E = np.int64(0)
    for e in range(len(i)):
        r = x[j[e]] - x[i[e]] - d[e]
        E += -r * np.int64(lo[e]) if r < 0 else r * np.int64(hi[e])
    return E


@nb.njit(cache=True)
def _start(i, j, d, lo, hi, x, phi, ptr, un):
    """Clip the flow to what the labels allow; count the arcs of the relations on their kink; excess of every node."""
    n = 0
    for e in range(len(i)):
        a, b = i[e], j[e]
        t = x[b] - x[a]
        h, l = np.int64(hi[e]), np.int64(lo[e])
        if t > d[e]:
            p = h
        elif t < d[e]:
            p = -l
        else:
            p = min(max(np.int64(phi[e]), -l), h)
            if h + l > 0:
                ptr[a + 1] += 1
                ptr[b + 1] += 1
                n += 1
        phi[e] = p
        un[b] += p
        un[a] -= p
    for v in range(len(un)):
        ptr[v + 1] += ptr[v]
    return n


@nb.njit(cache=True)
def _arcs(i, j, d, lo, hi, x, ptr, arc, to):
    """arc = 2 e at the tail of relation e, 2 e + 1 at its head."""
    for e in range(len(i)):
        a, b = i[e], j[e]
        if x[b] - x[a] == d[e] and np.int64(hi[e]) + np.int64(lo[e]) > 0:
            k = ptr[a]
            arc[k], to[k] = 2 * e, b
            ptr[a] = k + 1
            k = ptr[b]
            arc[k], to[k] = 2 * e + 1, a
            ptr[b] = k + 1
    for v in range(len(ptr) - 1, 0, -1):  # the fill moved every start to the next one
        ptr[v] = ptr[v - 1]
    ptr[0] = 0


@nb.njit(inline='always')
def _left(c, lo, hi, phi):
    e = c >> 1
    return np.int64(lo[e]) + phi[e] if c & 1 else np.int64(hi[e]) - phi[e]


@nb.njit(cache=True)
def _relabel(m, ptr, arc, to, lo, hi, phi, tcap, d, q):
    INF = m + 1
    h = t = 0
    for v in range(m):
        if tcap[v] > 0:
            d[v] = 1
            q[t] = v
            t += 1
        else:
            d[v] = INF
    while h < t:
        v = q[h]
        h += 1
        for k in range(ptr[v], ptr[v + 1]):
            u = to[k]
            if d[u] == INF and _left(arc[k] ^ 1, lo, hi, phi) > 0:
                d[u] = d[v] + 1
                q[t] = u
                t += 1


@nb.njit(cache=True)
def _run(m, ptr, arc, to, lo, hi, phi, ex, tcap, d):
    """Push-relabel, first phase, as in SpiraFolia's mincut.py, on implicit residuals. d[v] <= m: v can still reach the sink."""
    INF = m + 1
    cur = ptr[:-1].copy()
    ring = np.empty(m + 1, np.int32)
    inq = np.zeros(m, np.bool_)
    flow = np.int64(0)
    while True:
        _relabel(m, ptr, arc, to, lo, hi, phi, tcap, d, ring)
        cur[:] = ptr[:-1]
        h = t = cnt = 0
        inq[:] = False
        for v in range(m):
            if ex[v] > 0 and d[v] < INF:
                ring[t] = v
                t = t + 1 if t < m else 0
                cnt += 1
                inq[v] = True
        if cnt == 0:
            break
        work = 0
        limit = 6 * m + len(to)
        while cnt > 0 and work < limit:
            v = ring[h]
            h = h + 1 if h < m else 0
            cnt -= 1
            inq[v] = False
            while ex[v] > 0:
                if tcap[v] > 0 and d[v] == 1:
                    f = min(ex[v], tcap[v])
                    ex[v] -= f
                    tcap[v] -= f
                    flow += f
                    if ex[v] == 0:
                        break
                k = cur[v]
                end = ptr[v + 1]
                while k < end:
                    u = to[k]
                    if d[v] == d[u] + 1:
                        c = arc[k]
                        r = _left(c, lo, hi, phi)
                        if r > 0:
                            f = min(ex[v], r)
                            phi[c >> 1] += -f if c & 1 else f
                            ex[v] -= f
                            ex[u] += f
                            if not inq[u]:
                                ring[t] = u
                                t = t + 1 if t < m else 0
                                cnt += 1
                                inq[u] = True
                            if ex[v] == 0:
                                break
                    k += 1
                cur[v] = k
                if ex[v] == 0:
                    break
                dm = 1 if tcap[v] > 0 else INF
                for k in range(ptr[v], end):
                    w = d[to[k]] + 1
                    if w < dm and _left(arc[k], lo, hi, phi) > 0:
                        dm = w
                work += end - ptr[v]
                d[v] = min(dm, INF)
                cur[v] = ptr[v]
                if d[v] >= INF:
                    break
    return flow


def best_move(m, i, j, d, lo, hi, x, phi):
    """Subset S minimising E(x + 1_S) and what it gains. phi is changed in place and stays a valid flow for the next move."""
    ptr = np.zeros(m + 1, np.int64)
    ex = np.zeros(m, np.int64)
    n = _start(i, j, d, lo, hi, x, phi, ptr, ex)
    arc = np.empty(2 * n, np.int32 if 2 * len(i) <= I32 else np.int64)
    to = np.empty(2 * n, np.int32)
    _arcs(i, j, d, lo, hi, x, ptr, arc, to)
    tcap = np.maximum(-ex, 0)
    np.maximum(ex, 0, out=ex)
    neg = int(tcap.sum())
    h = np.empty(m, np.int32)
    val = int(_run(m, ptr, arc, to, lo, hi, phi, ex, tcap, h)) - neg
    return (h <= m, -val) if val < 0 else (np.zeros(m, bool), 0)


@nb.njit(cache=True)
def _key(e, i, j, d, group):
    """(low group, high group * 1024 + d + 512) of a relation, whether it was turned round; low = high: inside one group."""
    a, b, k = np.int64(group[i[e]]), np.int64(group[j[e]]), np.int64(d[e])
    return (b, a * 1024 - k + 512, True) if a > b else (a, b * 1024 + k + 512, False)


@nb.njit(cache=True)
def _sort_rows(i, j, d, group, n):
    """Relations between different groups, ordered by (low, high, d): their order, row starts, number of different ones."""
    ptr = np.zeros(n + 1, np.int64)
    for e in range(len(i)):
        a, b = group[i[e]], group[j[e]]
        if a != b:
            ptr[min(a, b) + 1] += 1
    for v in range(n):
        ptr[v + 1] += ptr[v]
    order = np.empty(ptr[n], np.int32)
    pos = ptr[:-1].copy()
    for e in range(len(i)):
        a, b = group[i[e]], group[j[e]]
        if a != b:
            a = min(a, b)
            order[pos[a]] = e
            pos[a] += 1
    u = 0
    for v in range(n):
        s, t = ptr[v], ptr[v + 1]
        if s == t:
            continue
        key = np.empty(t - s, np.int64)
        for k in range(s, t):
            key[k - s] = _key(order[k], i, j, d, group)[1]
        if t - s < 24:
            for k in range(1, t - s):
                x, y = key[k], order[s + k]
                q = k - 1
                while q >= 0 and key[q] > x:
                    key[q + 1], order[s + q + 1] = key[q], order[s + q]
                    q -= 1
                key[q + 1], order[s + q + 1] = x, y
        else:
            o = np.argsort(key)
            order[s:t] = order[s:t][o]
            key = key[o]
        u += 1
        for k in range(1, t - s):
            u += key[k] != key[k - 1]
    return order, ptr, u


@nb.njit(cache=True)
def _sum_rows(i, j, d, lo, hi, group, order, ptr, I, J, D, L, H):
    """Returns the largest lo + hi, so that the caller sees whether the type of L and H was wide enough."""
    u, top = -1, np.int64(0)
    for v in range(len(ptr) - 1):
        last, l, h = np.int64(-1), np.int64(0), np.int64(0)
        for k in range(ptr[v], ptr[v + 1]):
            e = order[k]
            _, key, turned = _key(e, i, j, d, group)
            if key != last:
                u += 1
                I[u], J[u], D[u] = v, key >> 10, (key & 1023) - 512
                l = h = np.int64(0)
                last = key
            if turned:
                l += hi[e]
                h += lo[e]
            else:
                l += lo[e]
                h += hi[e]
            top = max(top, l + h)
            L[u], H[u] = l, h
    return top


def contract(i, j, d, lo, hi, group, n):
    """Relations between groups, parallel ones summed, ordered by (i, j, d) with i < j."""
    if len(d) and max(-int(d.min()), int(d.max())) > 500:
        raise OverflowError('a relation asks for more than 500 wraps')
    if len(i) > I32:
        raise OverflowError('more than 2^31 relations')
    order, ptr, u = _sort_rows(i, j, d, group, n)
    I, J, D = np.empty(u, np.int32), np.empty(u, np.int32), np.empty(u, np.int16)
    for t in (np.int32, np.int64):
        L, H = np.empty(u, t), np.empty(u, t)
        if _sum_rows(i, j, d, lo, hi, group, order, ptr, I, J, D, L, H) <= np.iinfo(t).max:
            return I, J, narrow(D, np.int8, np.int16), L, H
    raise OverflowError('slopes beyond 64 bits')


@nb.njit(inline='always')
def _find(p, v):
    while p[v] != v:
        p[v] = p[p[v]]
        v = p[v]
    return v


@nb.njit(inline='always')
def _join(p, a, b):
    a, b = _find(p, a), _find(p, b)
    if a < b:
        p[b] = a
    elif b < a:
        p[a] = b


@nb.njit(cache=True)
def _number(p):
    """Components numbered in the order of their smallest node, as scipy's connected_components numbers them. In place."""
    n = 0
    for v in range(len(p)):
        if p[v] == v:
            p[v] = n
            n += 1
        else:
            p[v] = p[p[v]]  # the root is smaller and holds its number by now
    return n


@nb.njit(cache=True)
def _flatten(p):
    for v in range(len(p)):
        p[v] = p[p[v]]


@nb.njit(cache=True)
def _cascade(q, ci, cj, cw, cd, si, sj, left, g, off, wmin, p, bad):
    for v in range(len(p)):
        p[v] = v
        bad[v] = False
    for e in range(len(ci)):
        a, b = ci[e], cj[e]
        if cw[e] > wmin and cd[e] == 0 and left[a] and left[b] and q[a, 0] == q[b, 0] and q[a, 1] == q[b, 1] and q[a, 2] == q[b, 2]:
            _join(p, a, b)
    _flatten(p)
    for e in range(len(si)):
        if p[si[e]] == p[sj[e]]:
            bad[p[si[e]]] = True
    n = 0
    for v in range(len(p)):  # the number of a group is kept at its smallest node, as -1 - number
        r = v if p[v] == v else p[v]
        if r == v:
            num = n
            n += 1
            p[v] = -1 - num
        else:
            num = -1 - p[r]
        if left[v] and not bad[r]:
            g[v] = off + num
            left[v] = False
    return n


@nb.njit(cache=True)
def _rank(g, top):
    seen = np.zeros(top, np.bool_)
    for v in range(len(g)):
        seen[g[v]] = True
    to = np.empty(top, np.int32)
    n = 0
    for k in range(top):
        to[k] = n
        n += seen[k]
    for v in range(len(g)):
        g[v] = to[g[v]]
    return n


def cascade(C, ci, cj, cw, cd, si, sj, sizes, wmin=0.3):
    """As solve.cascade of SpiraFolia: patches that share a coarse cell and touch firmly move together; a group stacked on itself is split
    at the next smaller size. Groups are int32 in the same order."""
    wmin = cw.dtype.type(wmin)  # numpy compares a float32 array with a number in float32
    m = len(C)
    top = m * (1 + len(sizes))
    t = np.int32 if top <= I32 else np.int64
    g = np.arange(m, dtype=t)
    left = np.ones(m, bool)
    p, bad = np.empty(m, np.int32), np.empty(m, bool)
    off = m
    for size in sizes:
        q = np.empty((m, 3), np.int32)
        for a in range(3):
            q[:, a] = C[:, a].astype(np.float64) // size
        off += _cascade(q, ci, cj, cw, cd, si, sj, left, g, off, wmin, p, bad)
        del q
    del left, p, bad
    _rank(g, off)
    return g.astype(np.int32, copy=False)


@nb.njit(cache=True)
def _sheets(i, j, d, w, x, wmin, p):
    for v in range(len(p)):
        p[v] = v
    for e in range(len(i)):
        if w[e] > wmin and x[j[e]] - x[i[e]] == d[e]:
            _join(p, i[e], j[e])
    _flatten(p)


def sheets(m, i, j, d, w, x, wmin):
    p = np.empty(m, np.int32)
    _sheets(i, j, d, w, x, w.dtype.type(wmin), p)
    _number(p)
    return p


@nb.njit(cache=True)
def slopes(i, j, w, up, first, a, b, f, SCALE, lo, hi):
    """Integer slopes: contacts (e < first) w on both sides, stacking a or b times w, times f of both ends. Returns the largest lo + hi."""
    top = np.int64(0)
    for e in range(len(w)):
        v = np.float64(w[e])
        if e < first:
            l = h = np.int64(np.rint(SCALE * v))
        else:
            g = f[i[e]] * f[j[e]] if len(f) else 1.0
            l = np.int64(np.rint(SCALE * ((a if up[e] else b) * v * g)))
            h = np.int64(np.rint(SCALE * ((b if up[e] else a) * v * g)))
        top = max(top, l + h)
        lo[e], hi[e] = l, h
    return top


@nb.njit(cache=True)
def _merge_order(i, j, d, n):
    """Relations between different groups by (low, high, d, not turned), equal ones in their old order; row starts; how many differ."""
    ptr = np.zeros(n + 1, np.int64)
    for e in range(len(i)):
        if i[e] != j[e]:
            ptr[min(i[e], j[e]) + 1] += 1
    for v in range(n):
        ptr[v + 1] += ptr[v]
    pos = ptr[:-1].copy()
    o = np.empty(ptr[n], np.int32)
    for e in range(len(i)):
        if i[e] != j[e]:
            v = min(i[e], j[e])
            o[pos[v]] = e
            pos[v] += 1
    u = 0
    for v in range(n):
        s, t = ptr[v], ptr[v + 1]
        if s == t:
            continue
        key = np.empty(t - s, np.int64)
        for k in range(s, t):
            key[k - s] = _merge_key(i, j, d, o[k])
        q = np.argsort(key, kind='mergesort')
        o[s:t] = o[s:t][q]
        key = key[q]
        u += 1
        for k in range(1, t - s):
            u += key[k] != key[k - 1]
    return o, ptr, u


@nb.njit(inline='always')
def _merge_key(i, j, d, e):
    a, b, k = np.int64(i[e]), np.int64(j[e]), np.int64(d[e])
    return (a * 1024 - k + 512) * 2 if a > b else (b * 1024 + k + 512) * 2 + 1


@nb.njit(cache=True)
def _merge_sum(i, j, d, w, o, ptr, I, J, D, U, W):
    u = -1
    for v in range(len(ptr) - 1):
        last, sum_ = np.int64(-1), 0.0
        for k in range(ptr[v], ptr[v + 1]):
            key = _merge_key(i, j, d, o[k])
            if key != last:
                u += 1
                I[u], J[u], D[u], U[u] = v, key >> 11, ((key >> 1) & 1023) - 512, key & 1
                last, sum_ = key, 0.0
            sum_ += w[o[k]]
            W[u] = sum_


def merge(n, i, j, d, w):
    """Sum parallel relations between groups. The flag says that the relation was not turned round, i.e. on which side of the kink it is steep."""
    if len(d) and max(-int(d.min()), int(d.max())) > 500:
        raise OverflowError('a relation asks for more than 500 wraps')
    if len(i) > I32 or n > I32:
        raise OverflowError('more than 2^31 relations or nodes')
    o, ptr, u = _merge_order(i, j, d, n)
    out = np.empty(u, np.int32), np.empty(u, np.int32), np.empty(u, np.int16), np.empty(u, bool), np.empty(u, np.float32)
    _merge_sum(i, j, d, w, o, ptr, *out)
    return out[0], out[1], narrow(out[2], np.int8, np.int16), out[3], out[4]


def components(m, i, j):
    """Connected components of all relations."""
    p = np.empty(m, np.int32)
    _join_all(i, j, p)
    _number(p)
    return p


@nb.njit(cache=True)
def _join_all(i, j, p):
    for v in range(len(p)):
        p[v] = v
    for e in range(len(i)):
        _join(p, i[e], j[e])
    _flatten(p)


class Laplacian:
    """Weighted graph Laplacian without a stored matrix: one weight per relation and the relations sorted by their head, 12 bytes together
    against about 70 for the sparse matrices. The relations must be sorted by (i, j), as contract() returns them. A row is then its
    incoming relations, the diagonal, its outgoing relations: columns in ascending order, so that sums are those of a sorted CSR matrix."""

    def __init__(s, m, i, j, d):
        s.m, s.i, s.j, s.d = m, i, j, d
        if not _sorted(i, j):
            o = np.lexsort((d, j, i))
            s.i, s.j, s.d, s.o = i[o], j[o], d[o], o
        else:
            s.o = None
        s.out, s.at, s.into = _rows(m, s.i, s.j)
        s.dst, s.src = s._parallel()
        s.w = np.empty(len(i))
        s.dg = np.empty(m)

    def weigh(s, lo, hi, scale, x=None):
        """Weights for the labels x. Returns the diagonal and the right-hand side."""
        if s.o is not None:
            lo, hi = lo[s.o], hi[s.o]
        a, b = np.zeros(s.m), np.zeros(s.m)
        _weigh(s.i, s.j, s.d, lo, hi, float(scale), np.zeros(0) if x is None else x, s.w, a, b)
        a -= b
        del b
        s.w[s.dst] = s.w[s.src]
        _diagonal(s.i, s.j, s.w, s.out, s.at, s.into, s.dg)
        return s.dg, a

    def _parallel(s):
        """Three or more parallel relations: their sum depends on the order. scipy's sort is not stable, so it is asked for the order it gives;
        the weights of such relations change places (dst <- src) after the right-hand side is made."""
        first = _three(s.i, s.j)
        none = np.zeros(0, np.int64)
        if not len(first):
            return none, none
        rows = np.unique(np.r_[s.i[first], s.j[first]]).astype(np.int64)
        ptr = np.r_[0, np.cumsum(s.out[rows + 1] - s.out[rows] + s.at[rows + 1] - s.at[rows])]
        col, e = np.empty(ptr[-1], np.int32), np.empty(ptr[-1])
        _gather(s.i, s.j, s.out, s.at, s.into, rows, ptr, col, e)
        A = csr_matrix((e, col, ptr), (len(rows), s.m))
        A.sort_indices()
        dst, src = np.empty(len(A.data), np.int64), np.empty(len(A.data), np.int64)
        n = _places(s.at, s.into, rows, A.indptr, A.indices, A.data, dst, src)
        return dst[:n].copy(), src[:n].copy()

    def times(s, x):
        y = np.empty(s.m)
        _times(s.i, s.j, s.w, s.out, s.at, s.into, s.dg, x.ravel(), y)
        return y


@nb.njit(cache=True)
def _sorted(i, j):
    for e in range(1, len(i)):
        if i[e] < i[e - 1] or (i[e] == i[e - 1] and j[e] < j[e - 1]):
            return False
    for e in range(len(i)):
        if i[e] >= j[e]:
            return False
    return True


@nb.njit(cache=True)
def _rows(m, i, j):
    out, at = np.zeros(m + 1, np.int64), np.zeros(m + 1, np.int64)
    for e in range(len(i)):
        out[i[e] + 1] += 1
        at[j[e] + 1] += 1
    for v in range(m):
        out[v + 1] += out[v]
        at[v + 1] += at[v]
    into = np.empty(len(i), np.int32)
    for e in range(len(i)):
        into[at[j[e]]] = e
        at[j[e]] += 1
    for v in range(m, 0, -1):
        at[v] = at[v - 1]
    at[0] = 0
    return out, at, into


@nb.njit(cache=True)
def _weigh(i, j, d, lo, hi, scale, x, w, a, b):
    for e in range(len(i)):
        if len(x):
            r = x[j[e]] - x[i[e]] - d[e]
            w[e] = (lo[e] if r < 0 else hi[e]) / scale / max(abs(r), 0.05) + 1e-6
        else:
            w[e] = max(lo[e], hi[e]) / scale
        v = w[e] * d[e]
        a[j[e]] += v
        b[i[e]] += v


@nb.njit(cache=True)
def _fill(i, j, w, out, at, into, u, v, buf, start):
    """The off-diagonal weights of the rows u .. v, one after another, parallel relations summed."""
    n = 0
    for r in range(u, v):
        start[r - u] = n
        last = -1
        for k in range(at[r], at[r + 1]):
            e = into[k]
            if i[e] == last:
                buf[n - 1] += w[e]
            else:
                buf[n] = w[e]
                n += 1
                last = i[e]
        last = -1
        for e in range(out[r], out[r + 1]):
            if j[e] == last:
                buf[n - 1] += w[e]
            else:
                buf[n] = w[e]
                n += 1
                last = j[e]
    return n


def _diagonal(i, j, w, out, at, into, dg, part=1 << 18):
    """Row sums with numpy's reduceat, as scipy adds them up (it is not one after another)."""
    dg[:] = 0
    for u in range(0, len(dg), part):
        v = min(u + part, len(dg))
        buf = np.empty(at[v] - at[u] + out[v] - out[u])
        start = np.empty(v - u, np.int64)
        n = _fill(i, j, w, out, at, into, u, v, buf, start)
        full = np.nonzero(np.diff(np.r_[start, n]))[0]
        if len(full):
            dg[u + full] = np.add.reduceat(buf[:n], start[full])
    dg += 1e-6


@nb.njit(parallel=True, cache=True)
def _times(i, j, w, out, at, into, dg, x, y):
    for v in nb.prange(len(dg)):
        s = 0.0
        k = at[v]
        while k < at[v + 1]:
            c, t = i[into[k]], w[into[k]]
            k += 1
            while k < at[v + 1] and i[into[k]] == c:
                t += w[into[k]]
                k += 1
            s += -t * x[c]
        s += dg[v] * x[v]
        e = out[v]
        while e < out[v + 1]:
            c, t = j[e], w[e]
            e += 1
            while e < out[v + 1] and j[e] == c:
                t += w[e]
                e += 1
            s += -t * x[c]
        y[v] = s


@nb.njit(cache=True)
def _three(i, j):
    """First of every three or more relations between the same two nodes."""
    out = []
    e = 0
    while e < len(i):
        k = e + 1
        while k < len(i) and i[k] == i[e] and j[k] == j[e]:
            k += 1
        if k - e > 2:
            out.append(e)
        e = k
    r = np.empty(len(out), np.int64)
    for k in range(len(out)):
        r[k] = out[k]
    return r


@nb.njit(cache=True)
def _gather(i, j, out, at, into, rows, ptr, col, e):
    for r in range(len(rows)):
        n, v = ptr[r], rows[r]
        for k in range(out[v], out[v + 1]):
            col[n], e[n] = j[k], k
            n += 1
        for k in range(at[v], at[v + 1]):
            col[n], e[n] = i[into[k]], into[k]
            n += 1


@nb.njit(cache=True)
def _places(at, into, rows, ptr, col, e, dst, src):
    n = 0
    for turn in range(2):  # outgoing first: they fix the new places; then the incoming lists point to those
        if turn:
            new = {np.int64(-1): np.int64(-1)}
            for k in range(n):
                new[src[k]] = dst[k]
        for r in range(len(rows)):
            v, a = rows[r], ptr[r]
            slot = at[v]
            while a < ptr[r + 1]:
                b = a + 1
                while b < ptr[r + 1] and col[b] == col[a]:
                    b += 1
                if b - a > 2 and col[a] > v and not turn:
                    low = np.int64(e[a:b].min())
                    for k in range(a, b):
                        dst[n], src[n] = low + k - a, np.int64(e[k])
                        n += 1
                if col[a] < v:
                    if b - a > 2 and turn:
                        for k in range(a, b):
                            into[slot + k - a] = new[np.int64(e[k])]
                    slot += b - a
                a = b
    return n
