"""Do the local spacing of wraps and closed loops say which stacking links are wrong? python more_probe.py WORK ROOT '{"cap": 6000}'
Trained on one trace group, scored on the other; each kind of evidence alone and together."""
import json, os, sys
import numpy as np
SRC = os.environ['SRC']
from foliation import io, scroll
sys.path.insert(0, SRC + '/bench')
import winding as W
from clf import Clf
from more import Loops, pitch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

work, root, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
me = json.load(open(work + '/region.json'))
s = scroll.Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work,
                  me['level'], slab=me['slab'], second=me.get('second'), log=lambda *a: print(*a, flush=True))
C = Clf(s, s.load, W.traces(root, s), W.wrap, {'g': 0})
rng = np.random.default_rng(0)
data = {0: [], 1: []}
for k in range(s.n):
    r = s.load('relations', k)
    X, y, g = C.rows(k, r)[1]
    cen, nor, I, J, ok, t = C.xyz['s']
    want = X[:, 2] + 1
    sd = r['sd'].astype(np.float32)
    mid = ((cen[I] + cen[J]) / 2).astype(np.float64)
    ps = [pitch(mid, sd, n) for n in (64, 1024)]
    loops = Loops(C.A, C.size, I, J, want, ok)
    for gr in (0, 1):
        m = np.nonzero(g == gr)[0]
        if len(m) > v.get('cap', 6000):
            m = np.sort(rng.choice(m, v.get('cap', 6000), replace=False))
        if len(m):
            Q = np.column_stack([q for p in ps for q in (p[m], sd[m] / p[m])])
            data[gr].append((X[m], Q, loops.features(I[m], J[m], want[m]), C.ct_rows(cen, nor, I[m], J[m]), y[m]))
    del loops
    print('slab', k, 'done', flush=True)
data = {q: [np.concatenate([u[i] for u in val]) for i in range(5)] for q, val in data.items()}
sets = dict(geometry=(0,), pitch=(1,), loops=(2,), geometry_pitch=(0, 1), geometry_loops=(0, 2), geometry_ct=(0, 3), all_but_ct=(0, 1, 2), all=(0, 1, 2, 3))
res = {}
for t in (0, 1):
    ya, yb = data[t][4], data[1 - t][4]
    for what, use in sets.items():
        a, b = (np.concatenate([data[q][i] for i in use], 1) for q in (t, 1 - t))
        p = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(a, ya).predict_proba(b)[:, 1]
        top = np.argsort(-p)[:max(int(yb.sum()) // 4, 1)]
        row = dict(wrong=round(float(yb.mean()), 4), auc=round(float(roc_auc_score(yb, p)), 3), ap=round(float(average_precision_score(yb, p)), 3),
                   precision_top_quarter=round(float(yb[top].mean()), 3), train=len(ya), test=len(yb))
        res[f'train{t} {what}'] = row
        print('MOREPROBE train group', t, what, json.dumps(row), flush=True)
json.dump(res, open(work + '/score.json', 'w'), indent=1)
