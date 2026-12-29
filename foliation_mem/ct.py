"""Raw CT along the line between two linked patches: the mean profile of five parallel rays and what it shows."""
from collections import OrderedDict
from multiprocessing.pool import ThreadPool
import numpy as np

URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr'
T = np.linspace(-0.25, 1.25, 37)  # along the link, a quarter of it beyond each end
WIDTH = 37 + 10


class CT:
    def __init__(s, origin, keep=1800):
        from foliation import io
        s.v = io.Volume(URL, '0')
        s.ch = np.array(s.v.a.chunks)
        s.origin, s.keep, s.cache, s.pool = np.asarray(origin), keep, OrderedDict(), ThreadPool(32)

    def sample(s, Q):  # (n, 3) voxels of the volume, nearest voxel; 0 outside
        Q = np.rint(Q).astype(np.int32)
        out = np.zeros(len(Q), np.float32)
        inside = np.nonzero(((Q >= 0) & (Q < s.v.shape)).all(1))[0]
        c = Q[inside] // s.ch.astype(np.int32)
        key = (c[:, 0].astype(np.int64) * 4096 + c[:, 1]) * 4096 + c[:, 2]
        order = np.argsort(key, kind='stable')
        u, first = np.unique(key[order], return_index=True)
        at = np.r_[first, len(order)]
        chunk = lambda k: (k // 4096 // 4096, k // 4096 % 4096, k % 4096)

        def load(k):
            lo = np.array(chunk(k)) * s.ch
            return s.v.a[tuple(slice(l, min(l + d, e)) for l, d, e in zip(lo, s.ch, s.v.shape))]

        new = [int(k) for k in u if int(k) not in s.cache]
        for k, a in zip(new, s.pool.map(load, new)):
            s.cache[k] = a
        for n, k in enumerate(u.tolist()):
            m = inside[order[at[n]:at[n + 1]]]
            q = Q[m] - (np.array(chunk(k)) * s.ch).astype(np.int32)
            a = s.cache[k]
            s.cache.move_to_end(k)
            out[m] = a[q[:, 0], q[:, 1], q[:, 2]]
        while len(s.cache) > s.keep:
            s.cache.popitem(last=False)
        return out

    def features(s, A, B, N, batch=100000):
        """A, B: the two ends (n, 3) in region voxels, N: the normal at A. In batches of neighbours, so chunks are read once."""
        F = np.zeros((len(A), WIDTH), np.float32)
        M = ((A + B) / 2).astype(np.int64) // 128
        order = np.lexsort((M[:, 2], M[:, 1], M[:, 0]))
        for i in range(0, len(A), batch):
            m = order[i:i + batch]
            F[m] = s._some(A[m].astype(np.float64), B[m].astype(np.float64), N[m].astype(np.float64))
        return F

    def _some(s, A, B, N):
        d = B - A
        L = np.linalg.norm(d, axis=1)
        u = d / np.maximum(L, 1e-6)[:, None]
        e1 = np.cross(u, N)
        bad = np.linalg.norm(e1, axis=1) < 0.1
        e1[bad] = np.cross(u[bad], [1.0, 0, 0]) + 1e-3
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(u, e1)
        base = A[:, None] + T[None, :, None] * d[:, None]
        R = np.stack([s.sample((base + o[:, None]).reshape(-1, 3) + s.origin).reshape(len(A), len(T))
                      for o in (0 * e1, 3 * e1, -3 * e1, 3 * e2, -3 * e2)])
        P = R.mean(0)
        scale = np.maximum(P.mean(1, keepdims=True), 1)
        P = P / scale
        ins = (T >= 0) & (T <= 1)
        Q = P[:, ins]
        peak = (Q[:, 1:-1] > Q[:, :-2]) & (Q[:, 1:-1] >= Q[:, 2:])
        ends = (P[:, np.argmin(np.abs(T))] + P[:, np.argmin(np.abs(T - 1))]) / 2
        valley, top = Q.min(1), Q.max(1)
        travel = np.abs(np.diff(Q, axis=1)).sum(1)
        spread = R[:, :, ins].mean(2).std(0) / scale[:, 0]
        across = R[:, :, ins].std(0).mean(1) / scale[:, 0]
        return np.column_stack([P, peak.sum(1), ends, valley, top, ends - valley, travel, spread, across, scale[:, 0], L])
