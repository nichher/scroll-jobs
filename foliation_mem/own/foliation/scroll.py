"""foliation-scroll PREDICTION --umbilicus AXIS.json --size Z Y X --work DIR --out DIR

Many slabs of a scroll, one solve. Patches and relations are computed slab by slab and kept in the work directory, all winding
numbers are solved together, and the surfaces are again built slab by slab. The result is one surface per turn of the scroll,
over the whole height, as tifxyz. Every stage continues where an interrupted run stopped."""

import argparse
import hashlib
import json
import os
import shutil
import time
from functools import partial
import numpy as np
from scipy.spatial import cKDTree
from . import fibres, field, graph, io, lean, mesh, pipeline, relate
from .solve import SCALE, Problem, cascade
from .stored import Stored

REACH, SIZES = 24.0, (96, 48, 24, 16)  # largest gap to bridge and group sizes, in voxels
SECOND = 0.2  # weight of stacking relations of patches that only the second prediction has
PIN = 1e5  # weight of a hand-placed point: more than all evidence around it


def load_points(path, scale=1.0):
    """Point collections as VC3D saves them: a list of (positions zyx, winding numbers), one per collection. Points without a
    number are on the same wrap."""
    with open(path) as f:
        c = json.load(f)['collections']
    q = [[v['points'][k] for k in sorted(v['points'], key=int)] for v in (c.values() if isinstance(c, dict) else c)]
    return [
        (
            np.array([p['p'][::-1] for p in v], np.float64) * scale,
            np.array([p.get('wind_a') or 0.0 for p in v], np.float64),
        )
        for v in q
        if len(v) > 1
    ]


def _moved(centre, origin, z):
    """The axis in the coordinates of a region."""
    return centre(np.asarray(z) + origin[0]) - origin


merge = lean.merge


class Groups:
    """Patch -> group of every slab, on disk if there is a folder for it: 4 bytes a patch, and only three slabs are needed at once."""

    def __init__(s, folder=None):
        s.folder, s.d = folder, {}

    def __setitem__(s, k, q):
        if s.folder:
            s.d[k] = os.path.join(s.folder, f'groups{k:03d}.npy')
            np.save(s.d[k], q)
        else:
            s.d[k] = q

    def __getitem__(s, k):
        return np.load(s.d[k], mmap_mode='r') if s.folder else s.d[k]


class Joint:
    """Slabs `ks` as one problem. Patches that touch firmly inside a coarse cell move together (see solve.cascade).

    All relations in one set of arrays, contacts first (`first` of them), then stacking: i, j, d, w, up. The problem of the solve uses
    the same i, j and d and adds only its slopes and its flow."""

    def __init__(s, ks, relations, patches, sizes=SIZES, threads=None, folder=None):
        s.at, s.group, C, cnt, R = {}, Groups(folder), [], [], []
        s.n = 0
        for k in ks:
            r = relations(k)
            p = patches(k)
            c = p['cnt'].astype(np.float64)
            X = p['C']
            a = (r['cik'] == 0) & (r['cjk'] == 0)
            u = [r[e][a] for e in ('ci', 'cj', 'cw', 'cd')]
            a = (r['sik'] == 0) & (r['sjk'] == 0)
            q = cascade(X, *u, *(r[e][a] for e in ('si', 'sj')), sizes)
            del a, u
            n = int(q.max()) + 1 if len(q) else 0
            w = np.bincount(q, c, n)
            C.append(np.stack([np.bincount(q, X[:, x] * c, n) / w for x in range(3)], 1))
            cnt.append(w)
            s.at[k] = s.n
            s.group[k] = q
            s.n += n
            del r, p, c, X, q
        for k in ks:
            r = relations(k)
            one = []
            for e, d, w in (('c', 'cd', 'cw'), ('s', 'sc', 'sw')):
                i, j = s.nodes(k, r, e + 'i'), s.nodes(k, r, e + 'j')
                d, w = r[d], r[w]
                u = (i >= 0) & (j >= 0)
                if not u.all():
                    i, j, d, w = i[u], j[u], d[u], w[u]
                one.append(merge(s.n, i, j, d.astype(np.int16) + (e == 's'), w))
                del i, j, d, w, u
            R.append(one)
            del r
        s.pins = (np.zeros(0, np.int64),) * 3
        if threads:  # the pieces of the fibres follow after the groups of patches
            for k in ks:
                r = threads(k)
                y = s.n + r['piece']
                g = s.at[k] + s.group[k][r['patch']]
                o = s.n + r['along']
                s.n += len(r['C'])
                R.append(
                    [
                        merge(
                            s.n,
                            np.r_[g, o - 1],
                            np.r_[y, o],
                            np.r_[r['d'], r['step']],
                            np.r_[fibres.WEIGHT * r['count'], np.full(len(o), fibres.ALONG)],
                        )
                    ]
                )
                C.append(r['C'])
                cnt.append(np.zeros(len(r['C'])))
        s.first = sum(len(r[0][0]) for r in R)
        s.i, s.j, s.d, s.up, s.w = (
            np.concatenate([_take(r, e, c) for e in (0, 1) for r in R if len(r) > e]) for c in range(5)
        )
        s.C, s.cnt = np.concatenate(C), np.concatenate(cnt)

    cont = property(lambda s: tuple(v[: s.first] for v in (s.i, s.j, s.d, s.up, s.w)))
    stack = property(lambda s: tuple(v[s.first :] for v in (s.i, s.j, s.d, s.up, s.w)))

    def nodes(s, k, r, e):
        """Node at one end of every relation of slab k, -1 if it lies in a slab that is not part of the problem."""
        i, step = r[e], r[e + 'k']
        o = np.full(len(i), -1, np.int32)
        for t in (-1, 0, 1):
            if k + t in s.at:
                u = np.nonzero(step == t)[0]
                o[u] = s.at[k + t] + s.group[k + t][i[u]]
        return o

    def problem(s, a, b, f=np.zeros(0), into=None):
        """`f`: a factor per node for its stacking relations. `into`: an earlier problem of the same relations, whose slopes are replaced."""
        n, m = len(s.i), len(s.pins[0])
        if into is None:
            if m:
                i, j, d = (np.r_[u, v] for u, v in zip((s.i, s.j, s.d.astype(np.int64)), s.pins))
            else:
                i, j, d = s.i, s.j, s.d
            into = Problem.raw(s.n, i, j, d, *(np.empty(n + m, np.int64 if m else np.int32) for _ in range(2)))
        pin = int(np.rint(SCALE * PIN))
        into.lo[n:] = into.hi[n:] = pin
        top = lean.slopes(s.i, s.j, s.w, s.up, s.first, a, b, f, SCALE, into.lo[:n], into.hi[:n])
        if top > lean.I32 and into.lo.dtype == np.int32:  # does not fit: once more with room
            into.lo, into.hi = (np.empty(n + m, np.int64) for _ in range(2))
            into.lo[n:] = into.hi[n:] = pin
            lean.slopes(s.i, s.j, s.w, s.up, s.first, a, b, f, SCALE, into.lo[:n], into.hi[:n])
        into.narrow()
        return into

    def sheets(s, x):
        i, j, d, _, w = s.cont
        return lean.sheets(s.n, i, j, d, w, x, 0.05)

    def solve(s, a=1.0, b=0.05, settle=8000, log=None, state=None):
        """Coarse to fine, then once more with the stacking of small sheets weakened, as in solve.layers."""
        p = s.problem(a, b)
        x, at = None, 0  # `at`: the stage that x belongs to; an interrupted solve goes on with the labels of its last cut
        me = np.array([s.n, len(s.i), a, b, settle], float)
        if state and os.path.exists(state):
            z = np.load(state)
            if np.array_equal(z['me'], me):
                x, at = z['x'].astype(np.int64), float(z['at'])
                if log:
                    log(f'going on in stage {at}')

        last = [time.time()]

        def keep(stage, every=120):
            def f(x):
                if state and time.time() - last[0] > every:
                    np.savez(state + '.part.npz', x=x.astype(np.int32), at=stage, me=me)
                    os.replace(state + '.part.npz', state)
                    last[0] = time.time()

            return f

        i, j, d, _, w = s.cont
        si, sj = s.stack[:2]
        for stage, z in enumerate(((384, 192, 96), (192, 96))):
            if at > stage:
                continue
            q = cascade(s.C, i, j, w, d, si, sj, z)
            n = int(q.max()) + 1
            c = p.contract(q, n)
            if log:
                log(f'groups up to {z[0]} voxels: {n} nodes, {len(c.i)} relations')
            del p  # made again when it is needed: half a second against 8 bytes a relation
            if x is not None and at < stage:
                x = np.rint(np.bincount(q, x, n) / np.bincount(q, minlength=n))
            x = c.solve(x, keep=keep(stage))[q]
            if log:
                log(f'  {c.steps} cuts')
            del c, q
            at = stage + 0.5  # labels of all nodes, not of the groups
            keep(stage + 1 if stage else 0.5, 0)(x)
            p = s.problem(a, b)
        ok = True
        if at < 3:
            x = p.solve(x, keep=keep(2))
            ok = p.optimal
            if log:
                log(f'all relations: {p.steps} cuts, optimal: {ok}')
            if ok and not settle:
                keep(2, 0)(x)
        if settle:
            if at < 3:
                q = s.sheets(x)
                f = np.minimum(np.bincount(q, s.cnt)[q] / settle, 1.0)
                if state and ok:
                    np.save(state + '.f.npy', f)
                    keep(3, 0)(x)
            else:
                f = np.load(state + '.f.npy')
            s.problem(a, b, f, into=p)  # the flow stays: a valid start for the cuts of the new slopes
            x = p.solve(x, keep=keep(3))
            ok &= p.optimal
        s.final = p  # the problem that x solves, with the flow of its last cut (margin.py reads it)
        return x, bool(ok)


def _take(r, e, c):
    """Column c of one slab's relations, given up by the list as it is joined."""
    v = r[e][c]
    r[e] = r[e][:c] + (None,) + r[e][c + 1 :]
    return v


class Scroll:
    def __init__(
        s,
        path,
        origin,
        shape,
        centre,
        work,
        level='0',
        hand=None,
        points=(),
        threads=None,
        second=None,
        tile=512,
        slab=256,
        workers=4,
        log=print,
        tidy=False,
    ):
        s.tidy = tidy
        s.path, s.origin, s.shape, s.level, s.work, s.tile, s.slab, s.workers = (
            path,
            np.asarray(origin, int),
            tuple(int(v) for v in shape),
            level,
            work,
            tile,
            slab,
            workers,
        )
        s.n = -(-s.shape[0] // slab)
        t0 = time.time()
        s.axis = graph.Axis(partial(_moved, centre, s.origin), hand)
        s.log = lambda m: log(f'[{time.time() - t0:7.1f}s] {m}') if log else None
        os.makedirs(work, exist_ok=True)
        s.points = [(P - s.origin, w) for P, w in points]
        s.threads = threads
        s.second = second and pipeline.Region(second[0], s.origin, s.shape, second[1])  # (path, level)
        me = dict(path=path, origin=[int(v) for v in s.origin], shape=list(s.shape), level=level, slab=slab)
        if second:
            me['second'] = list(second)
        f = s.file('region.json')
        if os.path.exists(f):
            old = json.load(open(f))
            hand = old.pop('hand', None)
            if old != me:
                raise ValueError(f'{work} belongs to another region: {old}')
            if s.axis.hand is None:
                s.axis.hand = hand
            elif hand is None:
                json.dump(dict(me, hand=s.axis.hand), open(f, 'w'))
            elif hand != s.axis.hand:
                raise ValueError(
                    f'{work} was computed with the direction of winding {hand:+d}: use a new work directory'
                )
        else:
            json.dump(dict(me, hand=hand) if hand else me, open(f, 'w'))

    def file(s, name):
        return os.path.join(s.work, name)

    def save(s, name, **d):  # appears under its name only once it is complete
        t = s.file(f'part{os.getpid()}.npz')
        np.savez(t, **d)
        os.replace(t, s.file(name))

    def load(s, kind, k):
        return np.load(s.file(f'{kind}{k:03d}.npz'))

    def missing(s, kind):
        return [k for k in range(s.n) if not os.path.exists(s.file(f'{kind}{k:03d}.npz'))]

    # 1. patches and raw relations of every slab
    def extract(s):
        todo = s.missing('patches')
        if not todo:
            return
        from multiprocessing import get_context

        read = pipeline.Region(s.path, s.origin, s.shape, s.level, s.second)
        Y, X = s.shape[1:]
        with get_context('spawn').Pool(s.workers, maxtasksperchild=8) as pool:
            for k in todo:
                top = min(s.slab * (k + 1), s.shape[0])
                jobs = [
                    (read, (s.slab * k, y, x), (top, min(y + s.tile, Y), min(x + s.tile, X)), s.shape, 6, 40.0)
                    for y in range(0, Y, s.tile)
                    for x in range(0, X, s.tile)
                ]
                parts = []
                for r in pool.imap(_job, jobs):
                    parts.append(r)
                whole, column = (
                    (lambda e: np.concatenate([p.pop(e) for p in parts])),
                    (lambda e: np.concatenate([p[e].pop(0) for p in parts])),
                )  # freed as they are joined
                key = whole('key')
                od = np.argsort(key)
                key = key[od]
                m = len(key)
                out = dict(key=key, **{e: whole(e)[od] for e in ('C', 'N', 'cnt') + (('other',) if s.second else ())})
                away = {}
                for e, names in (('cont', ('ci', 'cj', 'cn')), ('hits', ('hi', 'hj', 'hs', 'hn', 'hd'))):
                    for n in names:
                        v = column(e)
                        if n[1] in 'ij':  # keys -> positions; partners outside the slab follow after its own patches
                            i = np.minimum(np.searchsorted(key, v), max(m - 1, 0)).astype(np.int32)
                            u = np.nonzero(key[i] != v if m else np.ones(len(v), bool))[0]
                            away[n] = u, v[u]
                            v = i
                        out[n] = v
                ext = np.unique(np.concatenate([v for _, v in away.values()]))
                for n, (u, v) in away.items():
                    out[n][u] = m + np.searchsorted(ext, v)
                s.save(f'patches{k:03d}.npz', ext=ext, **out)
                s.log(f'slab {k + 1}/{s.n}: {m} patches')
                del out, away, key, od

    # 2. weighted relations, each owned by one slab
    def relate(s, k, hand=None, block=4096, box=None):
        ax = s.axis if hand is None else graph.Axis(s.axis.centre, hand)
        parts = []
        m = len(s.load('patches', k)['key'])
        turn, sign = np.zeros(m, np.float32), np.ones(m, np.int8)

        def cuts(n):
            c = np.linspace(0, n, int(np.ceil(n / block)) + 1)
            c[0], c[-1] = -np.inf, np.inf
            return list(zip(c[:-1], c[1:]))

        for y0, y1 in cuts(s.shape[1]) if box is None else [(box[0][0], box[1][0])]:
            for x0, x1 in cuts(s.shape[2]) if box is None else [(box[0][1], box[1][1])]:
                b = relate.Block(
                    lambda j: s.load('patches', j),
                    k,
                    s.n,
                    (s.slab * k, y0, x0),
                    (s.slab * (k + 1), y1, x1),
                    max(64, REACH + 16),
                    pipeline.CELL,
                )
                d, t, g = relate.relations(b, ax, REACH, SECOND)
                turn[b.idx[b.own]] = t[b.own]
                sign[b.idx[b.own]] = g[b.own]
                parts.append(d)
                del b, d, t, g
        if len(parts) == 1:
            return dict(parts[0], turn=turn, sign=sign)
        return dict({n: np.concatenate([p[n] for p in parts]) for n in parts[0]}, turn=turn, sign=sign)

    def direction(s, b=0.05, half=640, least=0.02):
        """The direction of winding which the inner wraps of three slabs contradict less. Further out a turn is long and torn so
        often that either direction can be had at almost the same price."""
        if s.axis.hand is not None:
            return
        E = {1: 0, -1: 0}
        for k in sorted({0, s.n // 2, s.n - 1}):
            z = s.slab * k, min(s.slab * (k + 1), s.shape[0])
            c = s.axis.centre(np.array([sum(z) / 2]))[0, 1:]
            lo, hi = np.maximum(c - half, 0).astype(int), np.minimum(c + half, s.shape[1:]).astype(int)
            p = s.load('patches', k)
            if (hi <= lo).any() or not ((p['C'][:, 1:] >= lo) & (p['C'][:, 1:] < hi)).all(1).any():
                continue
            Q = s.trace((z[0], *lo), (z[1], *hi)) if s.threads else None
            for h in E:
                r = s.relate(k, h, box=(lo, hi))
                v = Q and fibres.relations(
                    *Q, p['C'].astype(float), p['N'].astype(float), r['turn'], graph.Axis(s.axis.centre, h)
                )
                q = Joint((k,), lambda _: r, lambda _: p, (96, 48), v and (lambda _: v)).problem(1.0, b)
                E[h] += q.energy(q.solve())
        best = min(E, key=E.get)
        margin = E[-best] / max(E[best], 1) - 1
        s.log(f'direction of winding: {best:+d} (the other one contradicts the data {100 * margin:.1f}% more)')
        if margin < least:
            raise ValueError(
                f'the direction of winding is not clear here ({best:+d} by {100 * margin:.1f}%): give it with --hand 1 or --hand -1. It is the same at every height of a scroll'
            )
        s.axis.hand = best
        f = s.file('region.json')
        me = dict(json.load(open(f)), hand=s.axis.hand)
        json.dump(me, open(f, 'w'))

    def relations(s):
        for k in s.missing('relations'):
            s.save(f'relations{k:03d}.npz', **s.relate(k))
            s.log(f'slab {k + 1}/{s.n}: relations')
            if s.tidy:
                s.slim()

    def slim(s):
        """Raw relations of a slab are needed until its own and both neighbours' relations exist. Then they leave the disk (3/4 of the file)."""
        left = set(s.missing('relations'))
        for k in range(s.n):
            if not left & {k - 1, k, k + 1} and os.path.exists(s.file(f'patches{k:03d}.npz')):
                p = s.load('patches', k)
                if 'ci' in p.files:
                    s.save(f'patches{k:03d}.npz', **{e: p[e] for e in ('C', 'N', 'cnt')})

    def trace(s, lo, hi):
        """Fibres in a box of the region: points and the number of their fibre."""
        V, a = s.threads.read(s.origin + lo, s.origin + hi)
        q, f = fibres.trace(*V)
        return s.threads.points(q.astype(np.float64) + a) - s.origin, f

    def follow(s):
        me = json.dumps([s.threads.path, s.threads.to.tolist()])
        for k in range(s.n):
            if k not in s.missing('fibres') and str(s.load('fibres', k)['of']) == me:
                continue
            z0, z1 = s.slab * k, min(s.slab * (k + 1), s.shape[0])
            Q, f = s.trace((z0, 0, 0), (z1, *s.shape[1:]))
            p = s.load('patches', k)
            r = fibres.relations(
                Q, f, p['C'].astype(np.float64), p['N'].astype(np.float64), s.load('relations', k)['turn'], s.axis
            )
            s.save(f'fibres{k:03d}.npz', of=me, **r)
            s.log(f'slab {k + 1}/{s.n}: {len(np.unique(f))} fibres, {len(r["C"])} pieces of those around the scroll')

    # 3. one solve
    def pins(s, J, reach=12.0, off=4.0):
        """Differences in layer number that the hand-placed points ask for. Successive points of a collection are less than half a turn apart."""
        P = np.concatenate([p for p, _ in s.points])
        w = np.concatenate([w for _, w in s.points])
        c = np.concatenate([np.full(len(p), i) for i, (p, _) in enumerate(s.points)])
        at = np.floor(P[:, 0] / s.slab).astype(int)
        node, turn = np.full(len(P), -1), np.zeros(len(P))
        wrap = lambda a: (a + 0.5) % 1 - 0.5
        for k in np.unique(at[(at >= 0) & (at < s.n)]):
            p, r = s.load('patches', k), s.load('relations', k)
            C, N = p['C'], p['N']
            m = np.nonzero(at == k)[0]
            d, i = cKDTree(C).query(P[m], k=min(8, len(C)), distance_upper_bound=reach)
            near = np.isfinite(d)
            i = np.where(near, i, 0)
            h = np.where(near, np.abs(np.einsum('abc,abc->ab', P[m][:, None] - C[i], N[i])), np.inf)
            b = h.argmin(1)
            q = np.arange(len(m))
            i, ok = i[q, b], h[q, b] < off
            node[m[ok]] = J.at[k] + J.group[k][i[ok]]
            t = r['turn'][i[ok]].astype(np.float64)
            turn[m[ok]] = t + wrap(s.axis.turn(P[m[ok]]) - t)
        u = np.nonzero(node >= 0)[0]
        i, j = u[:-1], u[1:]
        e = c[i] == c[j]
        i, j = i[e], j[e]
        d = np.rint(w[j] - w[i] + wrap(turn[j] - turn[i]) - (turn[j] - turn[i])).astype(np.int64)
        e = node[i] != node[j]
        s.log(
            f'{len(P)} hand-placed points, {len(u)} on a surface, {e.sum()} relations, {(~e & (d != 0)).sum()} contradict a single group'
        )
        return node[i[e]], node[j[e]], d[e]

    def solve(s, a=1.0, b=0.05, settle=8000, min_points=150):
        settings = json.dumps([float(a), float(b), int(settle), int(min_points)]).encode()
        me = settings + b''.join(v.tobytes() for q in s.points for v in q)
        me = hashlib.sha256(me + (str(s.load('fibres', 0)['of']).encode() if s.threads else b'')).hexdigest()
        if (
            not s.missing('layers')
            and str(s.load('layers', 0)['points'] if 'points' in s.load('layers', 0) else hashlib.sha256().hexdigest())
            == me
        ):
            return
        for k in range(s.n):  # surfaces of an earlier solve with other points or fibres
            for kind in ('layers', 'surface'):
                if os.path.exists(s.file(f'{kind}{k:03d}.npz')):
                    os.remove(s.file(f'{kind}{k:03d}.npz'))
        rel = lambda k: s.load('relations', k)
        J = Joint(
            range(s.n),
            rel,
            lambda k: s.load('patches', k),
            threads=s.threads and (lambda k: s.load('fibres', k)),
            folder=s.work,
        )
        J.pins = s.pins(J) if s.points else J.pins
        s.log(f'{s.n} slabs, {J.n} groups of patches, {len(J.i)} relations')
        x, ok = J.solve(a, b, settle, s.log, None if s.points else s.file('state.npz'))
        s.log(f'solved, certified optimal: {ok}')
        q = J.sheets(x)
        size = np.bincount(q, J.cnt)[q]
        si, sj, sd, up, w = J.stack
        t = x[sj] - x[si] - sd
        bad = (w > 0.3) & np.where(up, t < 0, t > 0)
        loose = np.zeros(int(q.max()) + 1, bool)
        for i in (si[bad], sj[bad]):
            loose[q[i[size[i] < settle]]] = True
        up, dn = ([np.zeros(len(J.group[k]), bool) for k in range(s.n)] for _ in range(2))
        D = []  # which patches have a neighbour further out / further in
        for k in range(s.n):
            r = rel(k)
            t = x[J.nodes(k, r, 'sj')] - x[J.nodes(k, r, 'si')] - r['sc']
            D.append(r['sd'][t == 1][::50])
            for step in range(-1, 2):
                for has, e in ((up, 'si'), (dn, 'sj')):
                    v = (t > 0) & (r[e + 'k'] == step)
                    v.any() and has[k + step].__setitem__(r[e][v], True)
        pitch = float(np.median(np.concatenate(D))) if sum(map(len, D)) else 10.0
        use = ~loose[q] & (size >= min_points)
        x = x - x[use].min() if use.any() else x
        for k in range(s.n):
            g = J.at[k] + J.group[k]
            s.save(
                f'layers{k:03d}.npz',
                x=x[g].astype(np.int16),
                sheet=q[g].astype(np.int32),
                use=use[g],
                up=up[k],
                dn=dn[k],
                optimal=ok,
                pitch=pitch,
                points=me,
            )
        for e in ('', '.f.npy'):
            if os.path.exists(s.file('state.npz') + e):
                os.remove(s.file('state.npz') + e)

    def nothing(s, k):
        """The surface file of a slab without any."""
        s.save(
            f'surface{k:03d}.npz',
            key=np.zeros(0, np.int64),
            V=np.zeros((0, 3), np.float32),
            n=np.zeros(0, np.float32),
            ok=np.zeros(0, np.float32),
            T=np.zeros((0, 3), np.int32),
            first=0,
            vat=np.zeros(1, int),
            tat=np.zeros(1, int),
        )

    # 4. winding field and level sets of every slab, thinned to one vertex per cell and turn
    def surface(s, k, h=8 / 3, cell=8, halo=64, spread=2.7):
        z0, z1 = s.slab * k, min(s.slab * (k + 1), s.shape[0])
        a, b = max(z0 - halo, 0), min(z1 + halo, s.shape[0])
        C, N, lab, val, use, sheet, up, dn, sgn = ([] for _ in range(9))
        for j in range(max(k - 1, 0), min(k + 2, s.n)):
            p, l, r = s.load('patches', j), s.load('layers', j), s.load('relations', j)
            if not len(l['use']):  # a slab that was left out of the solve
                continue
            c = p['C']
            u = l['use'] & (c[:, 0] >= a - 8) & (c[:, 0] < b + 8)
            pitch = float(l['pitch'])
            C.append(c[u])
            N.append(p['N'][u])
            lab.append(np.minimum(np.sqrt(p['cnt'][u] / 64.0), 1.0))
            val.append(l['x'][u] + r['turn'][u])
            sheet.append(l['sheet'][u])
            up.append(l['up'][u])
            dn.append(l['dn'][u])
            sgn.append(r['sign'][u])
        if not sum(map(len, C)):
            return s.nothing(k)
        C, N, size, val, sheet, up, dn, sgn = map(np.concatenate, (C, N, lab, val, sheet, up, dn, sgn))
        del p, l, r, c, u
        e = np.zeros_like(N)
        e[np.arange(len(N)), np.abs(N).argmin(1)] = 1
        e -= N * np.einsum('ij,ij->i', e, N)[:, None]
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        f = np.cross(N, e)
        # nine points stand for a patch (it is flat to 0.15 voxels), then the ghosts (see field.ghosts): one array for both readers
        n, m = len(C), [np.nonzero(~up)[0], np.nonzero(~dn)[0]]
        P = np.empty((9 * n + sum(map(len, m)), 3), np.float32)
        w = np.empty(len(P), np.float32)
        kind = np.float32 if 9 * n > 1 << 22 else np.float64  # what Axis.turn returned for all of them at once
        for t, (u, v) in enumerate((u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)):
            q = P[t * n : (t + 1) * n]
            for x in range(0, n, 1 << 20):
                r = slice(x, x + (1 << 20))
                q[r] = C[r] + (spread * size[r])[:, None] * (u * e[r] + v * f[r])
                w[t * n : (t + 1) * n][r] = val[r] + (
                    (s.axis.turn(q[r]).astype(kind) - val[r] + 0.5) % 1 - 0.5
                ).astype(np.float32)
        del e, f, size, up, dn
        t = 9 * n
        for q, d in zip(m, (1, -1)):
            P[t : t + len(q)] = C[q] + d * pitch / 2 * (N[q] * sgn[q][:, None])
            w[t : t + len(q)] = val[q] + d / 2
            t += len(q)
        del C, N, val, sgn, m, q
        P[:, 0] -= a
        F = field.Field(P, w, (b - a,) + s.shape[1:], h, halo=halo)
        near = mesh.supporter(P[: 9 * n], w[: 9 * n], sheet)
        dims = [int(v // cell) + 2 for v in s.shape]
        parts = []
        quads = 0
        ax = graph.Axis(lambda q: s.axis.centre(np.asarray(q) + a), s.axis.hand)
        end = np.array([round((z1 - a) / h), *(v - 1 for v in F.shape[1:])])
        z = round((z0 - a) / h)
        n = round(s.tile / h)
        for y in range(0, end[1], n):
            for x in range(0, end[2], n):
                lo = np.array([z, y, x])
                hi = np.minimum(lo + [end[0], n, n], end)
                at = np.maximum(lo - 1, 0)
                V, L, W, Q, _ = field.owned(F.box(at, hi + 1), h, at, lo, ax)  # cells lo .. hi
                if not len(Q):
                    continue
                ok = near(V, W, at * h, (hi + 1) * h) >= 0
                L = np.rint(W - ax.turn(V)).astype(np.int32)
                V[:, 0] += a
                c = np.minimum(V // cell, np.array(dims) - 1).astype(np.int64)
                key, to = np.unique(
                    (((L.astype(np.int64) + 2048) * dims[0] + c[:, 0]) * dims[1] + c[:, 1]) * dims[2] + c[:, 2],
                    return_inverse=True,
                )
                parts.append(
                    (
                        key,
                        np.stack([np.bincount(to, V[:, i]) for i in range(3)], 1),
                        np.bincount(to),
                        np.bincount(to, ok),
                        key[mesh.triangles(to[Q])].reshape(-1, 3),
                    )
                )
                quads += len(Q)
        if not parts:
            return s.nothing(k)
        key, V, m, ok, T = (np.concatenate(v) for v in zip(*parts))
        key, to = np.unique(key, return_inverse=True)
        m = np.bincount(to, m)
        V = np.stack([np.bincount(to, V[:, i]) / m for i in range(3)], 1).astype(np.float32)
        ok = np.bincount(to, ok) / m
        L = (key // (dims[0] * dims[1] * dims[2]) - 2048).astype(np.int32)
        T = mesh.triangles(np.searchsorted(key, T))
        T = T[np.ptp(L[T], axis=1) <= 1]
        turnof = L[T].min(1)
        o = np.argsort(turnof, kind='stable')
        T, turnof = T[o], turnof[o]
        r = np.arange(int(L.min()), int(L.max()) + 2)
        s.save(
            f'surface{k:03d}.npz',
            key=key,
            V=V,
            n=m.astype(np.float32),
            ok=ok.astype(np.float32),
            T=T.astype(np.int32),
            first=r[0],
            vat=np.searchsorted(L, r),
            tat=np.searchsorted(turnof, r),
        )
        s.log(f'slab {k + 1}/{s.n}: {quads} quads, {len(V)} vertices kept')

    # 5. one surface per turn
    def wrap(s, n, fill=100.0, min_area=20000.0):
        """The surface of turn n over all slabs: vertices (zyx), triangles, supported share per vertex."""
        K, V, w, ok, T, L = [], [], [], [], [], []
        at = 0
        for k in range(s.n):
            d = Stored(s.file(f'surface{k:03d}.npz'))
            q = n - int(d['first'])
            vat, tat = d['vat'], d['tat']
            if not 0 <= q < len(tat) - 1 or tat[q + 1] == tat[q]:
                continue
            u = slice(vat[q], vat[min(q + 2, len(vat) - 1)])
            K.append(d['key'][u])
            L.append(np.arange(u.start, u.stop) >= vat[q + 1])  # belongs to turn n + 1
            V.append(d['V'][u])
            w.append(d['n'][u])
            ok.append(d['ok'][u])
            T.append(d['T'][tat[q] : tat[q + 1]].astype(np.int64) - u.start + at)
            at += len(K[-1])  # triangles across the cut use vertices of turn n + 1
        if not K:
            return
        K, V, w, ok, T, L = map(np.concatenate, (K, V, w, ok, T, L))
        K, first, to = np.unique(K, return_index=True, return_inverse=True)
        c = np.bincount(to, w)
        V = np.stack([np.bincount(to, V[:, x] * w) / c for x in range(3)], 1)
        ok = np.bincount(to, ok * w) / c
        T = mesh.triangles(to[T])
        W = L[first] + s.axis.turn(V)  # where wraps touch, a triangle can join two of them: the winding then jumps
        return mesh.close(V, T[np.ptp(W[T], axis=1) < 0.5], ok, fill, min_area)

    def turns(s):
        d = [d for d in (s.load('surface', k) for k in range(s.n)) if len(d['tat']) > 1]
        return range(min(int(q['first']) for q in d), max(int(q['first']) + len(q['tat']) - 1 for q in d))

    def run(s):
        s.extract()
        s.direction()
        s.relations()
        s.threads and s.follow()
        s.solve()
        [s.surface(k) for k in s.missing('surface')]


def _job(a):
    r = pipeline._job(a)
    c, h = r['cont'], r['hits']
    return dict(
        **{e: r[e] for e in ('other',) if e in r},
        key=r['key'],
        C=r['C'].astype(np.float32),
        N=r['N'].astype(np.float32),
        cnt=r['cnt'].astype(np.uint16),
        cont=[c[0], c[1], c[2].astype(np.float32)],
        hits=[h[0], h[1], h[2].astype(np.int8), h[3].astype(np.uint8), h[4].astype(np.float32)],
    )


def _write(a):
    """Flatten one turn and write each connected piece of it as a tifxyz."""
    s, n, out, step, fill, min_area = a
    m = s.wrap(n, fill, min_area)
    rows = []
    if m is None:
        return rows
    V, T, ok, piece = m
    for r in range(int(piece.max()) + 1 if len(piece) else 0):
        v = np.nonzero(piece == r)[0]
        if not len(v):
            continue
        new = np.full(len(V), -1)
        new[v] = np.arange(len(v))
        X = V[v]
        U, F, sg, W = mesh.flatten(X, new[T[piece[T[:, 0]] == r]])
        g, conf = mesh.to_grid(U, F, X, ok[v], step)
        if min(g.shape[:2]) < 2 or not (g[..., 0] >= 0).any():
            continue
        k = g[..., 0] >= 0
        g[k] += s.origin
        name = f'w{n:03d}_{r}'
        info = dict(
            turn=n,
            height=[float(X[:, 0].min() + s.origin[0]), float(X[:, 0].max() + s.origin[0])],
            area_vox2=float(W.sum()),
            bridged=float(1 - ok[v].mean()),
            **mesh.distortion(sg, W),
            unverified=r > 0,  # not the largest piece of its turn: right less often on the hand-made segments
        )
        io.write_tifxyz(os.path.join(out, name), g, step, name, dict(foliation=info))
        import tifffile

        tifffile.imwrite(os.path.join(out, name, 'support.tif'), (255 * conf).astype(np.uint8), compression='zlib')
        rows.append(dict(name=name, **info))
    return rows


def write_turns(s, out, step, fill, min_area, workers, memory, log, rows):
    """All turns, the largest first, as many at once as fit into `memory` GB. A turn that is written already is kept (out/rows)."""
    from multiprocessing import get_context

    size = dict.fromkeys(s.turns(), 0)
    for k in range(s.n):
        d = Stored(s.file(f'surface{k:03d}.npz'))
        vat, first = np.asarray(d['vat']), int(d['first'])
        for q in range(len(vat) - 1):
            if first + q in size:
                size[first + q] += int(vat[q + 1] - vat[q])
    of = f'{s.load("layers", 0)["points"]} {s.path} {s.origin} {s.shape} {step} {fill} {min_area}'  # results of other settings are not reused
    done, folder = {}, os.path.join(out, 'rows-' + hashlib.sha256(of.encode()).hexdigest()[:12])
    os.makedirs(folder, exist_ok=True)
    for n in size:
        if os.path.exists(f := os.path.join(folder, f'{n}.json')):
            done[n] = json.load(open(f))
    need = lambda n: 0.3 + 3.6e-6 * size[n] * max(1.0, np.log2(max(size[n], 2)) / 19)  # GB, measured on turns of 0.05 to 0.65 million vertices
    todo = sorted((n for n in size if n not in done), key=lambda n: -size[n])
    busy = {}
    with get_context('spawn').Pool(workers, maxtasksperchild=4) as pool:
        while todo or busy:
            for n in list(todo):
                if len(busy) < workers and (not busy or sum(map(need, busy)) + need(n) <= memory):
                    busy[n] = pool.apply_async(_write, ((s, n, out, step, fill, min_area),))
                    todo.remove(n)
            for n in [n for n, r in busy.items() if r.ready()]:
                r = done[n] = busy.pop(n).get()
                with open(os.path.join(folder, f'part{n}'), 'w') as f:
                    json.dump(r, f)
                os.replace(f.name, os.path.join(folder, f'{n}.json'))
                r and log(f'turn {n}: {len(r)} pieces, {sum(q["area_vox2"] for q in r) / 1e6:.1f} million square voxels')
            time.sleep(0.05)
    for n in sorted(done):
        rows += done[n]
    shutil.rmtree(folder)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog='foliation-scroll',
        description='One joint solve for a tall piece of a scroll, one surface per turn. Works slab by slab on disk and can be interrupted.',
    )
    p.add_argument('prediction', help='zarr / OME-Zarr (local path, https:// or s3://), .npy or .tif; foreground > 0')
    p.add_argument('--umbilicus', required=True, help='JSON with the scroll axis')
    p.add_argument('--umbilicus-scale', type=float, default=1.0)
    p.add_argument('--origin', type=int, nargs=3, default=(0, 0, 0), metavar=('Z', 'Y', 'X'))
    p.add_argument('--size', type=int, nargs=3, metavar=('Z', 'Y', 'X'), help='default: to the end of the volume')
    p.add_argument('--level', default='0', help='OME-Zarr level')
    p.add_argument(
        '--work',
        required=True,
        help='directory for intermediate files, about 1 GB per 256 slices of a whole cross-section',
    )
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument(
        '--hand',
        type=int,
        choices=(1, -1),
        help='direction of winding, the same for a whole scroll; default: found from the data',
    )
    p.add_argument(
        '--points',
        nargs='*',
        default=[],
        help='VC3D point collections (JSON): points on the same wrap or with relative winding numbers. After adding points, run the same command again: only the solve and the surfaces are repeated',
    )
    p.add_argument('--points-scale', type=float, default=1.0, help='from point to prediction coordinates')
    p.add_argument(
        '--second',
        metavar='PREDICTION',
        help='another surface prediction of the same scan; used only where the first one has nothing nearby, and with less weight',
    )
    p.add_argument(
        '--second-level', default='0', help='its level at which the voxels are the same as those of the first'
    )
    p.add_argument(
        '--fibres',
        help='published fibre prediction (*.lasagna.json) of the same scan: fibres that run around the scroll keep the wraps apart where the surface prediction is torn',
    )
    p.add_argument(
        '--fibres-to',
        type=float,
        nargs='+',
        default=[2.0],
        help='from voxels of the fibre prediction to voxels of the surface prediction: a factor, or 12 numbers, the rows of a 3 x 4 matrix in the order z y x',
    )
    p.add_argument('--fill', type=float, default=100.0, help='close holes up to about twice this radius, in voxels')
    p.add_argument('--min-area', type=float, default=20000.0, help='drop smaller pieces, in square voxels')
    p.add_argument('--memory', type=float, default=12.0, help='GB that writing the turns may use; a turn larger than that is written alone')
    p.add_argument('--tidy', action='store_true', help='remove raw relations from the work directory as soon as no stage needs them')
    p.add_argument('--step', type=float, default=20.0, help='voxels between tifxyz nodes')
    a = p.parse_args(argv)
    if len(a.fibres_to) not in (1, 12):
        p.error('--fibres-to takes 1 or 12 numbers')
    size = a.size or np.array(io.Volume(a.prediction, a.level).shape) - a.origin
    t = time.time()
    s = Scroll(
        a.prediction,
        a.origin,
        size,
        io.load_umbilicus(a.umbilicus, a.umbilicus_scale),
        a.work,
        a.level,
        hand=a.hand,
        second=(a.second, a.second_level) if a.second else None,
        points=[c for f in a.points for c in load_points(f, a.points_scale)],
        threads=a.fibres
        and fibres.Fibres(a.fibres, a.fibres_to[0] if len(a.fibres_to) == 1 else np.reshape(a.fibres_to, (3, 4))),
        workers=a.workers,
        tidy=a.tidy,
    )
    s.run()
    log, s.log = s.log, None  # the rest of `s` is sent to the workers
    os.makedirs(a.out, exist_ok=True)
    rows = []
    write_turns(s, a.out, a.step, a.fill, a.min_area, a.workers, a.memory, log, rows)
    with open(os.path.join(a.out, 'turns.json'), 'w') as f:
        json.dump(
            dict(
                prediction=a.prediction,
                origin=[int(v) for v in a.origin],
                size=[int(v) for v in size],
                optimal=bool(s.load('layers', 0)['optimal']),
                pieces=rows,
            ),
            f,
            indent=1,
        )
    print(
        f'{len(rows)} surfaces of {len(set(r["turn"] for r in rows))} turns written to {a.out} in {time.time() - t:.0f} s'
    )


if __name__ == '__main__':
    main()
