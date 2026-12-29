"""Classifier for relations that the traces contradict. Trained on relations between patches that lie on traces of ONE group,
applied to every relation; the score to read is that of the OTHER group (exact_group{1-g}).
cfg: g (training group) | thr (drop a relation with p above it) | pow (weight x (1-p)^pow) | cheat (use the labels themselves: upper bound)."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

NAMES = 'stack cross d w sd bridge dist dot off_i off_j cnt_i cnt_j deg_i deg_j dz tri tri_bad sdeg_i sdeg_j'.split()


class Clf:
    def __init__(s, sc, load, traces, wrap, cfg):
        s.s, s.load, s.cfg, s.wrap = sc, load, cfg, wrap
        Pt, Vt, Lt = traces
        s.P, s.V, s.g = Pt, Vt, (Lt > 43).astype(int)
        s.th = sc.axis.turn(Pt)
        s.at = (Pt[:, 0] // sc.slab).astype(int)
        s.pc, s.lc, s.model = {}, {}, None

    def patch(s, k):
        if k not in s.pc:
            p = s.load('patches', k)
            s.pc[k] = p['C'].astype(np.float32), p['N'].astype(np.float32), p['cnt'].astype(np.float32)
        return s.pc[k]

    def label(s, k):  # per patch: has a trace near, its winding by that trace, the trace's group
        if k not in s.lc:
            C = s.patch(k)[0]
            turn = s.load('relations', k)['turn'].astype(np.float64)
            m = np.nonzero(s.at == k)[0]
            has, xt, g = np.zeros(len(C), bool), np.zeros(len(C), np.int32), np.full(len(C), -1, np.int8)
            if len(m):
                dd, i = cKDTree(s.P[m]).query(C, distance_upper_bound=9.0)
                has = np.isfinite(dd)
                i = m[np.minimum(i, len(m) - 1)]
                xt = np.rint(s.V[i] - turn - s.wrap(s.th[i] - turn)).astype(np.int32)
                g = np.where(has, s.g[i], -1).astype(np.int8)
            s.lc[k] = has, xt, g
        return s.lc[k]

    def rows(s, k, r):
        """For contacts then stacking of slab k: features, label (1 wrong, 0 right, -1 unknown) and the group of the label."""
        ks = [t for t in (-1, 0, 1) if 0 <= k + t < s.s.n]
        size = {t: len(s.patch(k + t)[0]) for t in ks}
        base, n = {}, 0
        for t in ks:
            base[t] = n
            n += size[t]
        C, N, cnt = (np.concatenate([s.patch(k + t)[x] for t in ks]) for x in range(3))
        lab = [s.label(k + t) for t in ks]
        has, xt, g = (np.concatenate([u[x] for u in lab]) for x in range(3))
        ends = {}
        for e in ('c', 's'):
            out = []
            for end in ('i', 'j'):
                i, step = r[e + end].astype(np.int64), r[e + end + 'k']
                o = np.full(len(i), -1, np.int64)
                for t in ks:
                    o[step == t] = base[t] + i[step == t]
                out.append(o)
            ends[e] = out
        I, J = ends['c']
        D = r['cd'].astype(np.int8)
        u = (I >= 0) & (J >= 0)
        A = {}
        for d in (-1, 0, 1):
            a, b = u & (D == d), u & (D == -d)
            A[d] = sparse.csr_matrix((np.ones(a.sum() + b.sum(), np.float32), (np.r_[I[a], J[b]], np.r_[J[a], I[b]])), (n, n))
            A[d].data[:] = 1
        B = A[-1] + A[0] + A[1]
        s.A, s.size = A, n
        deg = np.asarray(B.sum(1)).ravel().astype(np.float32)
        sdeg = np.zeros(n, np.float32)
        for end in ends['s']:
            np.add.at(sdeg, end[end >= 0], 1)
        out, s.xyz = [], {}
        for e in ('c', 's'):
            I, J = ends[e]
            d = r[e + 'd' if e == 'c' else 'sc'].astype(np.int16)
            ok = (I >= 0) & (J >= 0)
            I, J = np.where(ok, I, 0), np.where(ok, J, 0)
            X = np.zeros((len(I), len(NAMES)), np.float32)
            v = C[J] - C[I]
            X[:, 0] = e == 's'
            X[:, 1] = (r[e + 'ik'] != 0) | (r[e + 'jk'] != 0)
            X[:, 2] = d
            X[:, 3] = r[e + 'w']
            X[:, 4] = r['sd'] if e == 's' else np.nan
            X[:, 5] = r['bridge'] if e == 'c' else 0
            X[:, 6] = np.sqrt((v * v).sum(1))
            X[:, 7] = np.abs((N[I] * N[J]).sum(1))
            X[:, 8] = np.abs((v * N[I]).sum(1))
            X[:, 9] = np.abs((v * N[J]).sum(1))
            X[:, 10], X[:, 11], X[:, 12], X[:, 13] = cnt[I], cnt[J], deg[I], deg[J]
            X[:, 14] = np.abs(v[:, 0])
            if e == 'c':  # paths of two contacts from i to j, and how many of them disagree with this relation
                pairs = {t: sum((A[a] @ A[t - a] for a in (-1, 0, 1) if -1 <= t - a <= 1), sparse.csr_matrix((n, n), dtype=np.float32)) for t in (-1, 0, 1)}
                tot = B @ B
                get = lambda M: np.asarray(M[I, J]).ravel()
                X[:, 15] = get(tot)
                good = np.zeros(len(I), np.float32)
                for t in (-1, 0, 1):
                    m = d == t
                    if m.any():
                        good[m] = np.asarray(pairs[t][I[m], J[m]]).ravel()
                X[:, 16] = 1 - good / np.maximum(X[:, 15], 1)
                del pairs, tot
            X[:, 17], X[:, 18] = sdeg[I], sdeg[J]
            want = d + (e == 's')  # stacking: stored one less than the step it stands for
            known = ok & has[I] & has[J] & (g[I] == g[J])
            y = np.where(known, (xt[J] - xt[I] != want).astype(np.int8), -1)
            out.append((X, y, np.where(known, g[I], -1)))
            s.xyz[e] = C, N, I, J, ok, xt[J] - xt[I] - want
        return out

    def train_ct(s):
        """Stacking only: how far the traces put the step from what is stored (-1 less, right, +1 more), from geometry and raw CT."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(0)
        data = {0: [], 1: []}
        for k in range(s.s.n):
            r = s.load('relations', k)
            X, y, g = s.rows(k, r)[1]
            C, N, I, J, ok, t = s.xyz['s']
            for gr in (0, 1):
                m = np.nonzero(g == gr)[0]
                if len(m) > 6000:
                    m = np.sort(rng.choice(m, 6000, replace=False))
                if len(m):
                    F = s.ct_rows(C, N, I[m], J[m])
                    data[gr].append((np.c_[X[m], F], np.clip(t[m], -1, 1) + 1))
        X, y = (np.concatenate([u[i] for u in data[s.cfg['g']]]) for i in (0, 1))
        Xt, yt = (np.concatenate([u[i] for u in data[1 - s.cfg['g']]]) for i in (0, 1))
        s.model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(X, y)
        p = s.model.predict_proba(Xt)
        best, conf = p.argmax(1), p.max(1)
        for c in (0.5, 0.7, 0.85):
            m = (best != 1) & (conf > c)
            print('CLF ct fix above', c, 'changed', int(m.sum()), 'of', len(yt), 'to the right step', round(float((best[m] == yt[m]).mean()), 3) if m.any() else 0,
                  'were wrong', round(float((yt[m] != 1).mean()), 3) if m.any() else 0, 'classes', np.bincount(yt, minlength=3).tolist(), flush=True)

    def ct_rows(s, C, N, I, J):
        from ct import CT
        if not hasattr(s, 'ct'):
            s.ct = CT(s.s.origin)
        return s.ct.features(C[I], C[J], N[I])

    def apply_ct(s, k, r):
        """Factors for contacts (all 1) and stacking weights, and the change of the stacking step (cfg fix: confidence needed)."""
        if s.model is None:
            s.train_ct()
        X = s.rows(k, r)[1][0]
        C, N, I, J = s.xyz['s'][:4]
        n = len(X)
        f, step = np.ones(n, np.float32), np.zeros(n, np.int16)
        ok = s.xyz['s'][4]
        for a in range(0, n, 500000):
            b = min(a + 500000, n)
            p = s.model.predict_proba(np.c_[X[a:b], s.ct_rows(C, N, I[a:b], J[a:b])])
            right = p[:, list(s.model.classes_).index(1)]
            if 'fix' in s.cfg:
                best = s.model.classes_[p.argmax(1)]
                m = (best != 1) & (p.max(1) > s.cfg['fix']) & ok[a:b]
                step[a:b][m] = best[m] - 1
            elif 'pow' in s.cfg:
                f[a:b] = np.where(ok[a:b], right ** s.cfg['pow'], 1)
            else:
                f[a:b] = np.where(ok[a:b], (1 - right) <= s.cfg.get('thr', 0.5), 1)
        print(f'clf slab {k}: mean stacking factor {f.mean() if n else 1:.4f}, steps changed {int((step != 0).sum())} of {n}', flush=True)
        return None, f, step

    def train(s):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        tr, te = [], []
        for k in range(s.s.n):
            r = s.load('relations', k)
            for (X, y, g), e in zip(s.rows(k, r), 'cs'):
                for t, into, cap in ((s.cfg['g'], tr, 120000), (1 - s.cfg['g'], te, 30000)):
                    m = np.nonzero(g == t)[0]
                    if len(m) > cap:
                        m = rng.choice(m, cap, replace=False)
                    into.append((X[m], y[m], np.full(len(m), k)))
                cross = X[:, 1] > 0
                print('RATE', k, e, 'within', int((~cross & (y >= 0)).sum()), round(float(y[~cross & (y >= 0)].mean()), 4) if (~cross & (y >= 0)).any() else 0,
                      'cross', int((cross & (y >= 0)).sum()), round(float(y[cross & (y >= 0)].mean()), 4) if (cross & (y >= 0)).any() else 0, flush=True)
        X, y = (np.concatenate([u[x] for u in tr]) for x in (0, 1))
        Xt, yt = (np.concatenate([u[x] for u in te]) for x in (0, 1))
        s.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200, random_state=0).fit(X, y)
        p = s.model.predict_proba(Xt)[:, 1]
        for name, m in (('contacts', Xt[:, 0] == 0), ('stacking', Xt[:, 0] == 1)):
            if len(np.unique(yt[m])) == 2:
                flag = p[m] > 0.5
                print('CLF', name, 'train', len(y), 'test', int(m.sum()), 'wrong', round(float(yt[m].mean()), 4), 'auc', round(float(roc_auc_score(yt[m], p[m])), 3),
                      'flagged', int(flag.sum()), 'precision', round(float(yt[m][flag].mean()), 3) if flag.any() else 0, flush=True)

    def apply(s, k, r):
        """Weights of contacts and stacking of slab k, scaled by what the classifier (or the labels) says."""
        if s.model is None and not s.cfg.get('cheat'):
            s.train()
        out = []
        for (X, y, g), e in zip(s.rows(k, r), 'cs'):
            if s.cfg.get('cheat'):
                p = (y == 1).astype(np.float32)
            else:
                p = np.concatenate([s.model.predict_proba(X[a:a + 2000000])[:, 1] for a in range(0, len(X), 2000000)] or [np.zeros(0)]).astype(np.float32)
            f = (p <= s.cfg.get('thr', 0.5)).astype(np.float32) if 'pow' not in s.cfg else (1 - p) ** s.cfg['pow']
            out.append(f)
            print(f'clf slab {k} {e}: mean factor {f.mean() if len(f) else 1:.4f}', flush=True)
        return out
