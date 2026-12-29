"""One variant of the 19-slab solve on saved patches and relations, scored like bench/winding.py: python var.py WORK ROOT '{"b": 0.1}'
Keys (all optional): a b settle | cwp swp (weights to this power) | bridge (factor on contacts across gaps)
gap [g, f] (stacking with a gap over g x the median gap weighted by f) | near [h, f] (the same below h x the median)
clf {...} (see clf.py)
robust [alpha, rounds] (solve, weaken the relations the optimum violates to alpha of their weight, solve again)."""
import glob, json, os, sys
import numpy as np
SRC = os.environ['SRC']
from foliation import io, scroll  # ours (PYTHONPATH), before winding.py puts the original first
sys.path.insert(0, SRC + '/bench')
import winding as W

work, root, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
me = json.load(open(work + '/region.json'))
s = scroll.Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(SRC + '/bench/PHerc0139_axis_9um.json'), work,
                  me['level'], slab=me['slab'], second=me.get('second'), log=lambda *a: print(*a, flush=True))
load = s.load
ORA = {}

def changed(kind, k):
    z = load(kind, k)
    if kind != 'relations':
        return z
    r = {n: z[n] for n in z.files}
    cw, sw, sd = r['cw'].astype(np.float32), r['sw'].astype(np.float32), r['sd'].astype(np.float32)
    cw, sw = cw ** np.float32(v.get('cwp', 1)), sw ** np.float32(v.get('swp', 1))
    cw[r['bridge']] *= np.float32(v.get('bridge', 1))
    m = np.median(sd) if len(sd) else 1
    if 'gap' in v:
        sw[sd > v['gap'][0] * m] *= np.float32(v['gap'][1])
    if 'near' in v:
        sw[sd < v['near'][0] * m] *= np.float32(v['near'][1])
    if 'pitch' in v:  # gap over the local median gap: above g weight x f, below h weight x f2, above two one step more
        if ('R', k) not in ORA:
            from more import pitch
            C = load('patches', k)['C'].astype(np.float64)
            i, j = r['si'].astype(np.int64), r['sj'].astype(np.int64)
            mid = C[np.where(r['sik'] == 0, i, np.where(r['sjk'] == 0, j, 0))]
            ORA['R', k] = (sd / pitch(mid, sd)).astype(np.float32)
        q, c = ORA['R', k], v['pitch']
        if 'g' in c:
            sw[q > c['g']] *= np.float32(c['f'])
        if 'h' in c:
            sw[q < c['h']] *= np.float32(c['f2'])
        if 'two' in c:
            r['sc'] = (r['sc'].astype(np.int16) + (q > c['two'])).astype(np.int16)
        print(f'pitch slab {k}: ratio quantiles', np.round(np.quantile(q, [.05, .25, .5, .75, .95]), 2).tolist() if len(q) else [], flush=True)
    if 'clf' in v:
        if 'C' not in ORA:
            from clf import Clf
            Pt, Vt, Lt = W.traces(root, s)
            ORA['C'] = Clf(s, load, (Pt, Vt, Lt), W.wrap, v['clf'])
            ORA['F'] = {}
        if v['clf'].get('ct'):
            if k not in ORA['F']:
                ORA['F'][k] = ORA['C'].apply_ct(k, r)
            sw = sw * ORA['F'][k][1]
            r['sc'] = (r['sc'].astype(np.int16) + ORA['F'][k][2]).astype(np.int16)
        else:
            if k not in ORA['F']:
                ORA['F'][k] = ORA['C'].apply(k, r)
            cw, sw = cw * ORA['F'][k][0], sw * ORA['F'][k][1]
    r['cw'], r['sw'] = cw, sw
    if 'oracle' in v:  # an upper bound, not a method: relations that the traces contradict are taken out (contacts) or set right (stacking)
        from scipy.spatial import cKDTree
        if 'T' not in ORA:
            Pt, Vt, Lt = W.traces(root, s)
            ORA['T'] = Pt, Vt, (Lt > 43).astype(int), s.axis.turn(Pt)
        Pt, Vt, gt, tht = ORA['T']
        m = np.nonzero((Pt[:, 0] // s.slab).astype(int) == k)[0]
        C, turn = load('patches', k)['C'], r['turn'].astype(np.float64)
        dd, i = cKDTree(Pt[m]).query(C, distance_upper_bound=v.get('orad', 4.0))
        has = np.isfinite(dd)
        i = m[np.minimum(i, len(m) - 1)]
        xt = np.rint(Vt[i] - turn - W.wrap(tht[i] - turn)).astype(int)
        g = gt[i]
        if 'og' in v:  # only the traces of one group are known: the other group is the test
            has &= g == v['og']
        a = (r['cik'] == 0) & (r['cjk'] == 0)
        I, J = r['ci'], r['cj']
        bad = a & has[np.where(a, I, 0)] & has[np.where(a, J, 0)] & (g[np.where(a, I, 0)] == g[np.where(a, J, 0)])
        bad &= xt[np.where(a, J, 0)] - xt[np.where(a, I, 0)] != r['cd'].astype(int)
        if v['oracle'] in (1, 2):
            r['cw'] = np.where(bad, 0, cw).astype(np.float32)
        n1 = int(bad.sum())
        n2 = 0
        if v['oracle'] in (2, 3):
            a = (r['sik'] == 0) & (r['sjk'] == 0)
            I, J = np.where(a, r['si'], 0), np.where(a, r['sj'], 0)
            u = a & has[I] & has[J] & (g[I] == g[J])
            t = xt[J] - xt[I] - r['sc'].astype(int)
            r['sc'] = np.where(u, r['sc'].astype(int) + t - 1, r['sc']).astype(np.int16)
            n2 = int((u & (t != 1)).sum())
        print(f'oracle slab {k}: {n1} contacts against the traces, {n2} stacking relations set right', flush=True)
    if 'same' in v:  # facing patches closer than this may be one wrap (a split sheet): at least 0 apart
        r['sc'] = r['sc'].astype(np.int16) - (sd < v['same'])
    if 'two' in v:  # farther than this: a wrap is missing between them, at least 2 apart
        r['sc'] = r['sc'].astype(np.int16) + (sd > v['two'])
    return r

s.load = changed
if 'robust' in v:
    once = scroll.Joint.solve
    def robust(J, a=1.0, b=0.05, settle=8000, log=None, state=None):
        alpha, rounds = v['robust']
        x, ok = once(J, a, b, settle, log)
        w0 = J.w.copy()
        for n in range(rounds):
            t = x[J.j] - x[J.i] - J.d
            bad = np.where(J.up, t < 0, t > 0)
            bad[:J.first] = t[:J.first] != 0
            J.w = np.where(bad, w0 * np.float32(alpha), w0).astype(w0.dtype)
            log(f'robust round {n + 1}: {int(bad.sum())} of {len(bad)} relations violated')
            x, ok = once(J, a, b, settle, log)
        J.w = w0
        return x, ok
    scroll.Joint.solve = robust

for f in glob.glob(work + '/layers*.npz') + glob.glob(work + '/state.npz*'):
    os.remove(f)
s.solve(v.get('a', 1.0), v.get('b', 0.05), v.get('settle', 8000))
s.load = load

P, V, L = W.traces(root, s)
k = (P[:, 1:] >= 0).all(1) & (P[:, 1:] < s.shape[1:]).all(1)
P, V, L = P[k], V[k], L[k]
group = (L > 43).astype(int)
good = ~W.contradicting(P, V, group, s.slab)
Wd, sheet, near = W.Solved(s)(P)
at = (P[:, 0] // s.slab).astype(int)
ok = near & good
r = W.score(Wd, V, group, ok, at, sheet)
r['points'] = int(ok.sum())
for g in (0, 1):  # the two groups of traces apart: choose on one, confirm on the other
    r[f'exact_group{g}'] = W.score(Wd, V, group, ok & (group == g), at)['exact']
r['variant'] = v
if v.get('diag'):  # how the true difference of two related patches (from the traces) depends on their distance or weight
    from scipy.spatial import cKDTree
    th = s.axis.turn(P)
    BINS = dict(s=np.r_[0, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 41.0], c=np.r_[0, .02, .05, .1, .2, .4, .7, 1, 1.5, 9.0])
    out = {}
    for k in range(s.n):
        p, l, rr = s.load('patches', k), s.load('layers', k), s.load('relations', k)
        C, turn, x = p['C'], rr['turn'].astype(np.float64), l['x'].astype(int)
        m = np.nonzero(good & (at == k))[0]
        if len(m) < 10:
            continue
        dd, i = cKDTree(P[m]).query(C, distance_upper_bound=4.0)
        has = np.isfinite(dd)
        i = m[np.minimum(i, len(m) - 1)]
        xt = np.rint(V[i] - turn - W.wrap(th[i] - turn)).astype(int)
        g = group[i]
        zone = 'low' if k < 3 else 'mid' if k < 13 else 'high'
        for e, dk, val in (('s', 'sc', 'sd'), ('c', 'cd', 'cw')):
            a = (rr[e + 'ik'] == 0) & (rr[e + 'jk'] == 0)
            I, J = rr[e + 'i'][a], rr[e + 'j'][a]
            u = has[I] & has[J] & (g[I] == g[J])
            I, J, d0, val_ = I[u], J[u], rr[dk][a][u].astype(int), rr[val][a][u]
            t, ts = xt[J] - xt[I] - d0, x[J] - x[I] - d0
            kinds = [(e, np.ones(len(I), bool))] if e == 's' else [('c', ~rr['bridge'][a][u]), ('bridge', rr['bridge'][a][u])]
            for name, sel in kinds:
                bins = BINS[e]
                bb = np.clip(np.digitize(val_[sel], bins) - 1, 0, len(bins) - 2)
                H = out.setdefault(zone + ' ' + name, np.zeros((3, len(bins) - 1, 6)))
                np.add.at(H[0], (bb, np.clip(t[sel], -2, 3) + 2), 1)
                np.add.at(H[1], (bb, np.clip(ts[sel], -2, 3) + 2), 1)
                np.add.at(H[2], (bb, np.clip(t[sel], -2, 3) + 2), ts[sel] == t[sel])
    for name, H in out.items():
        print('DIAG', json.dumps(dict(name=name, bins=BINS['s' if name.endswith(' s') else 'c'].tolist(), true=H[0].tolist(), solved=H[1].tolist(), agree=H[2].tolist())), flush=True)
if v.get('diag2'):  # between two consecutive traces: surfaces of the prediction that belong to neither, against the change of the error
    from scipy.spatial import cKDTree
    e2 = np.rint(Wd - V).astype(int)
    for g in (0, 1):
        u, c = np.unique(e2[ok & (group == g)], return_counts=True)
        e2[group == g] -= u[c.argmax()]
    out2 = np.zeros((3, 3, 4))
    gaps = [[], [], []]
    tt = np.linspace(0, 1, 26)[1:-1]
    for k in range(s.n):
        p = s.load('patches', k)
        C, N = p['C'], p['N']
        tree = cKDTree(C)
        m = np.nonzero(ok & (at == k))[0]
        zone = 0 if k < 3 else 1 if k < 13 else 2
        for n in np.unique(L[m]):
            a, bb = m[L[m] == n][::5], m[L[m] == n + 1]
            if len(a) < 10 or len(bb) < 10:
                continue
            dd, j = cKDTree(P[bb]).query(P[a], distance_upper_bound=45.0)
            u = np.isfinite(dd) & (dd > 9)
            a, j, dd = a[u], bb[j[u]], dd[u]
            if not len(a):
                continue
            pts = P[a][:, None] + tt[None, :, None] * (P[j] - P[a])[:, None]
            q = pts.reshape(-1, 3)
            dq, i = tree.query(q, distance_upper_bound=9.0)
            i = np.minimum(i, len(C) - 1)
            hit = np.isfinite(dq) & (np.abs(np.einsum('ij,ij->i', q - C[i], N[i])) < 1.5)
            hit = hit.reshape(len(a), -1)
            pos = tt[None] * dd[:, None]
            hit &= (pos > 4.5) & (dd[:, None] - pos > 4.5)
            runs = (hit[:, 1:] & ~hit[:, :-1]).sum(1) + hit[:, 0]
            np.add.at(out2[zone], (np.clip(e2[j] - e2[a], -1, 1) + 1, np.minimum(runs, 3)), 1)
            gaps[zone].append(np.c_[dd, np.clip(e2[j] - e2[a], -1, 1), np.minimum(runs, 3)])
    for zn, name in enumerate(('low', 'mid', 'high')):
        G = np.concatenate(gaps[zn]) if gaps[zn] else np.zeros((0, 3))
        med = {f'{int(de)},{int(r_)}': [int(((G[:, 1] == de) & (G[:, 2] == r_)).sum()), float(np.median(G[(G[:, 1] == de) & (G[:, 2] == r_), 0])) if ((G[:, 1] == de) & (G[:, 2] == r_)).any() else 0] for de in (-1, 0, 1) for r_ in (0, 1, 2, 3)}
        print('DIAG2', json.dumps(dict(zone=name, table=out2[zn].tolist(), count_and_median_distance=med)), flush=True)
if v.get('ceil'):  # what the scorer gives when every patch near a trace carries that trace's own winding: the most any numbering can reach
    from scipy.spatial import cKDTree
    th = s.axis.turn(P)
    for rad in (4.0, 9.0):
        xs = []
        for k in range(s.n):
            C, turn, x = s.load('patches', k)['C'], s.load('relations', k)['turn'].astype(np.float64), s.load('layers', k)['x'].astype(int)
            m = np.nonzero(at == k)[0]
            if len(m):
                dd, i = cKDTree(P[m]).query(C, distance_upper_bound=rad)
                has = np.isfinite(dd)
                i = m[np.minimum(i, len(m) - 1)]
                x = np.where(has, np.rint(V[i] - turn - W.wrap(th[i] - turn)).astype(int), x)
            xs.append(x)
        Wc, _, nearc = W.Solved(s, x=xs)(P)
        okc = nearc & good
        q = W.score(Wc, V, group, okc, at)
        print('CEIL', rad, json.dumps(dict(exact=q['exact'], within_one=q['within_one'], g0=W.score(Wc, V, group, okc & (group == 0), at)['exact'], g1=W.score(Wc, V, group, okc & (group == 1), at)['exact'], by_slab=q['exact_by_slab'])), flush=True)
if v.get('dump'):  # where the errors are: a sample of the points with their error
    e = np.rint(Wd - V).astype(int)
    for g in (0, 1):
        u, c = np.unique(e[ok & (group == g)], return_counts=True)
        e[group == g] -= u[c.argmax()]
    i = np.random.default_rng(0).choice(np.nonzero(ok)[0], 600000, replace=False)
    Q = P[i]
    ax = s.axis
    cen = np.array([ax.centre(z + s.origin[0]) - s.origin for z in Q[::1000, 0]]) if hasattr(ax, 'centre') else None
    np.savez_compressed(work + '/points.npz', P=Q.astype(np.float32), e=e[i].astype(np.int8), L=L[i].astype(np.int16), turn=ax.turn(Q).astype(np.float32), sheet=sheet[i].astype(np.int32), V=V[i].astype(np.float32))
if v.get('surf'):  # written surfaces, one per turn, scored by bench/surfaces.py (the rule of SpiraFolia's results 1 and 3)
    import subprocess, time
    from multiprocessing import get_context
    t0 = time.time()
    for k in range(s.n):
        s.surface(k)
    import more, traceback
    if v.get('snap'):
        for k in range(s.n):
            print('snap slab', k, 'moved, of, mean distance', more.snap(s, k, *(v['snap'] if isinstance(v['snap'], list) else ())), flush=True)
    if v.get('cov'):
        try:
            r['stages'] = more.stages(s, P[good], V[good], group[good])
            print('STAGES', json.dumps(r['stages']), flush=True)
        except Exception:
            traceback.print_exc()
    step, fill, area = v['surf'] if isinstance(v['surf'], list) else (20.0, 100.0, 20000.0)
    del s.load
    s.log = None
    out = work + '/turns'
    os.makedirs(out, exist_ok=True)
    with get_context('fork').Pool(3, maxtasksperchild=4) as pool:
        for rows in pool.imap_unordered(scroll._write, [(s, n, out, float(step), float(fill), float(area)) for n in s.turns()]):
            if rows:
                print('turn', rows[0]['turn'], len(rows), 'pieces', flush=True)
    print('surfaces written in', int(time.time() - t0), 's', flush=True)
    subprocess.run([sys.executable, SRC + '/bench/surfaces.py', 'PHerc0139', root, work, 'ours=foliation:' + out, '--json', work + '/surfaces.json'], check=True)
    r['surface'] = json.load(open(work + '/surfaces.json'))['ours']
print('SCORE', json.dumps(r), flush=True)
json.dump(r, open(work + '/score.json', 'w'), indent=1)
