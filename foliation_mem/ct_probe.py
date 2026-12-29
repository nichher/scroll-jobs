"""Does the raw CT along the line between two linked patches say which links are wrong? python ct_probe.py WORK ROOT '{"cap": 6000}'
Same links and labels as clf.py. Classifier trained on one trace group, scored on the other: geometry alone, CT alone, both."""
import json, os, sys
from multiprocessing.pool import ThreadPool
import numpy as np
SRC = os.environ['SRC']
from foliation import io, scroll
sys.path.insert(0, SRC + '/bench')
import winding as W
from clf import Clf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

work, root, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
me = json.load(open(work + '/region.json'))
s = scroll.Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work,
                  me['level'], slab=me['slab'], second=me.get('second'), log=lambda *a: print(*a, flush=True))
CT = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr'
ct, pred = io.Volume(CT, '0'), io.Volume(me['path'], me['level'])
print('CT shape', ct.shape, 'prediction shape', pred.shape, 'chunks', ct.a.chunks, flush=True)
assert ct.shape == pred.shape
ch = np.array(ct.a.chunks)
origin = np.asarray(me['origin'])
T = np.linspace(-0.25, 1.25, 37)  # along the link, a quarter of it beyond each end
pool = ThreadPool(32)


def sample(Q):  # Q: (n, 3) voxels of the volume, nearest voxel; 0 outside
    Q = np.rint(Q).astype(np.int64)
    out = np.zeros(len(Q), np.float32)
    inside = np.nonzero(((Q >= 0) & (Q < ct.shape)).all(1))[0]
    c = Q[inside] // ch
    u, to = np.unique(c, axis=0, return_inverse=True)
    order = np.argsort(to.ravel(), kind='stable')
    at = np.r_[0, np.cumsum(np.bincount(to.ravel(), minlength=len(u)))]

    def one(n):
        m = inside[order[at[n]:at[n + 1]]]
        lo = u[n] * ch
        a = ct.a[tuple(slice(l, min(l + d, e)) for l, d, e in zip(lo, ch, ct.shape))]
        q = Q[m] - lo
        out[m] = a[q[:, 0], q[:, 1], q[:, 2]]

    pool.map(one, range(len(u)))
    return out


def features(A, B, N):
    """A, B: the two ends (n, 3). Mean profile of five parallel rays and what it shows."""
    d = B - A
    L = np.linalg.norm(d, axis=1)
    u = d / np.maximum(L, 1e-6)[:, None]
    e1 = np.cross(u, N)
    bad = np.linalg.norm(e1, axis=1) < 0.1
    e1[bad] = np.cross(u[bad], [1.0, 0, 0]) + 1e-3
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(u, e1)
    base = A[:, None] + T[None, :, None] * d[:, None]
    rays = []
    for o in (0 * e1, 3 * e1, -3 * e1, 3 * e2, -3 * e2):
        rays.append(sample((base + o[:, None]).reshape(-1, 3) + origin).reshape(len(A), len(T)))
    R = np.stack(rays)
    P = R.mean(0)
    scale = np.maximum(P.mean(1, keepdims=True), 1)
    P = P / scale
    ins = (T >= 0) & (T <= 1)
    Q = P[:, ins]
    peak = (Q[:, 1:-1] > Q[:, :-2]) & (Q[:, 1:-1] >= Q[:, 2:])
    ends = (P[:, np.argmin(np.abs(T))] + P[:, np.argmin(np.abs(T - 1))]) / 2
    valley = Q.min(1)
    top = Q.max(1)
    travel = np.abs(np.diff(Q, axis=1)).sum(1)
    spread = R[:, :, ins].mean(2).std(0) / scale[:, 0]
    across = R[:, :, ins].std(0).mean(1) / scale[:, 0]
    return np.column_stack([P, peak.sum(1), ends, valley, top, ends - valley, travel, spread, across, scale[:, 0], L])


Pt, Vt, Lt = W.traces(root, s)
C = Clf(s, s.load, (Pt, Vt, Lt), W.wrap, {'g': 0})
rng = np.random.default_rng(0)
data = {}  # (kind, group) -> list of (geometry, ct, label)
for k in range(s.n):
    r = s.load('relations', k)
    rows = C.rows(k, r)
    for (X, y, g), e in zip(rows, 'cs'):
        cen, nor, I, J, ok = C.xyz[e]
        for t in (0, 1):
            m = np.nonzero(g == t)[0]
            if len(m) > v.get('cap', 6000):
                m = np.sort(rng.choice(m, v.get('cap', 6000), replace=False))
            if not len(m):
                continue
            F = features(cen[I[m]].astype(np.float64), cen[J[m]].astype(np.float64), nor[I[m]].astype(np.float64))
            data.setdefault((e, t), []).append((X[m], F.astype(np.float32), y[m]))
    print('slab', k, 'done', flush=True)
data = {key: [np.concatenate([u[i] for u in val]) for i in range(3)] for key, val in data.items()}
res = {}
for e, name in (('c', 'contacts'), ('s', 'stacking')):
    for t in (0, 1):
        Xa, Fa, ya = data[e, t]
        Xb, Fb, yb = data[e, 1 - t]
        for what, a, b in (('geometry', Xa, Xb), ('ct', Fa, Fb), ('both', np.c_[Xa, Fa], np.c_[Xb, Fb])):
            model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(a, ya)
            p = model.predict_proba(b)[:, 1]
            top = np.argsort(-p)[:max(int(yb.sum()) // 4, 1)]
            row = dict(wrong=round(float(yb.mean()), 4), auc=round(float(roc_auc_score(yb, p)), 3), ap=round(float(average_precision_score(yb, p)), 3),
                       precision_top_quarter=round(float(yb[top].mean()), 3), train=len(ya), test=len(yb))
            res[f'{name} train{t} {what}'] = row
            print('CTPROBE', name, 'train group', t, what, json.dumps(row), flush=True)
json.dump(res, open(work + '/score.json', 'w'), indent=1)
