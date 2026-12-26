"""Scores of RULES_PEEK.md (numpy, scipy, PIL only).
  score.py control JOB LABELDIR OUT.json         rules 2 and 3 on PHerc0841 (LABELDIR holds inklabels3.npy, supervision3.npy = level-3 labels)
  score.py rank OUT.json PICDIR NTOP JOB [JOB..] rule 5 for the jobs of ONE scroll, pictures of the NTOP best on-sheet windows (rule 6)
A job folder holds meta.json and prob_u8.npy (L,h,w; 0 = no value, else 1 + round(254 p))."""
import sys, os, json
import numpy as np
WIN_MM, STEP_MM, MINVALID, LAG_MM = 8.0, 4.0, .70, (3.0, 6.0)     # lags: see DEVIATIONS (9 mm does not fit an 8 mm window)

def load(job):
    m = json.load(open(job + '/meta.json')); u = np.load(job + '/prob_u8.npy'); p = np.where(u > 0, (u.astype(np.float32) - 1) / 254, np.nan); return p, m

def auc(s, t):
    from scipy.stats import rankdata
    s = np.asarray(s, float); t = np.asarray(t, bool); n1, n0 = int(t.sum()), int((~t).sum())
    if n1 == 0 or n0 == 0: return float('nan')
    r = rankdata(s); return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def classes(ink, sup, px_um):
    """1 = INK (label shrunk 20 um), 2 = BARE (supervised, not ink, 0.3 to 1.0 mm from ink), as in the alien run"""
    from scipy import ndimage as nd
    d_in = nd.distance_transform_edt(ink) * px_um; d_out = nd.distance_transform_edt(~ink) * px_um; c = np.zeros(ink.shape, np.uint8)
    c[ink & (d_in > 20)] = 1; c[sup & ~ink & (d_out >= 300) & (d_out <= 1000)] = 2; return c

def shift(a, dy, dx):
    o = np.zeros_like(a); H, W = a.shape; ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy)); xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    o[yd, xd] = a[ys, xs]; return o

def auc_ci(p, c, px_um, rng, n=400, block_um=1870):
    g = np.isfinite(p) & (c > 0); y, x = np.nonzero(g); s = p[g]; t = c[g] == 1; a = auc(s, t); b = max(1, int(block_um / px_um)); bid = (y // b) * 100000 + x // b; u, inv = np.unique(bid, return_inverse=True)
    if n == 0: return a, None, int(t.sum()), int((~t).sum()), len(u)
    idx = [np.nonzero(inv == k)[0] for k in range(len(u))]; B = []
    for _ in range(n):
        k = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]); B.append(auc(s[k], t[k]))
    return a, [float(v) for v in np.nanquantile(B, [.025, .975])], int(t.sum()), int((~t).sum()), len(u)

def control(job, lab, out):
    p, m = load(job); r0, r1, c0, c1 = m['box']; px = m['px_um']; ink = np.load(lab + '/inklabels3.npy')[r0:r1, c0:c1] > 127; sup = np.load(lab + '/supervision3.npy')[r0:r1, c0:c1] > 127; ink &= sup
    assert ink.shape == p.shape[1:], (ink.shape, p.shape); c = classes(ink, sup, px); rng = np.random.default_rng(1); res = dict(px_um=px, by_offset={})
    for li, o in enumerate(m['offs']):
        a, ci, n1, n0, nb = auc_ci(p[li], c, px, rng, 400 if o in (0, 120, -120) else 0) if o in (0, 120, -120) else (auc(p[li][np.isfinite(p[li]) & (c > 0)], c[np.isfinite(p[li]) & (c > 0)] == 1), None, None, None, None)
        res['by_offset'][str(o)] = dict(auc=a, ci=ci, n_ink=n1, n_bare=n0, blocks=nb)
    k = int(round(2000 / px)); sh = {}
    for dy, dx in ((k, k), (k, -k), (-k, k), (-k, -k)):
        cs = classes(shift(ink, dy, dx), shift(sup, dy, dx), px); g = np.isfinite(p[0]) & (cs > 0); sh[f'{dy},{dx}'] = auc(p[0][g], cs[g] == 1)
    for dy, dx in ((k, 0), (-k, 0), (0, k), (0, -k)):                    # report-only: one axis at a time (lines make a 2 mm shift non-neutral)
        cs = classes(shift(ink, dy, dx), shift(sup, dy, dx), px); g = np.isfinite(p[0]) & (cs > 0); res.setdefault('shifted_one_axis_report_only', {})[f'{dy},{dx}'] = auc(p[0][g], cs[g] == 1)
    on = res['by_offset']['0']['auc']; offs = [res['by_offset']['120']['auc'], res['by_offset']['-120']['auc']]; res['shifted_2mm'] = sh; res['shifted_mean'] = float(np.mean(list(sh.values())))
    res['K_A1_on_sheet_auc_ge_0.80'] = bool(on >= .80); res['control_a_shift_in_0.42_0.58'] = bool(.42 <= res['shifted_mean'] <= .58)
    res['control_b_offsheet_weaker_at_least_0.10_below'] = bool(on - min(offs) >= .10); res['control_b_strict_both_signs'] = bool(on - max(offs) >= .10)
    res['mean_prob'] = dict(ink=float(np.nanmean(p[0][c == 1])), bare=float(np.nanmean(p[0][c == 2])), all=float(np.nanmean(p[0])))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))

def row_score(w, px):
    """larger over the two grid directions of the highest correlation of the mean-removed line profile with itself at lags LAG_MM"""
    best = -1.0
    for ax in (1, 0):
        n = np.isfinite(w).sum(ax); pr = np.where(n >= .3 * w.shape[ax], np.nansum(w, ax) / np.maximum(n, 1), np.nan)
        for k in range(int(round(LAG_MM[0] * 1000 / px)), int(round(LAG_MM[1] * 1000 / px)) + 1):
            a, b = pr[:-k], pr[k:]; g = np.isfinite(a) & np.isfinite(b)
            if g.sum() < 30: continue
            a, b = a[g] - a[g].mean(), b[g] - b[g].mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
            if d > 0: best = max(best, float((a * b).sum() / d))
    return best

def windows(pl, px):
    W, st = int(round(WIN_MM * 1000 / px)), int(round(STEP_MM * 1000 / px)); out = []
    for r in range(0, pl.shape[0] - W + 1, st):
        for c in range(0, pl.shape[1] - W + 1, st):
            w = pl[r:r + W, c:c + W]; f = float(np.isfinite(w).mean())
            if f >= MINVALID: out.append(dict(r=r, c=c, valid=f, M=float(np.nanmean(w)), R=row_score(w, px)))
    return out

def gray(a, lo=None, hi=None):
    g = np.isfinite(a)
    if lo is None: lo, hi = (np.nanquantile(a, [.01, .995]) if g.any() else (0, 1))
    return np.where(g, np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 235 + 20, 0).astype(np.uint8), (float(lo), float(hi))

def rank(out, pic, ntop, jobs):
    from scipy.stats import rankdata
    from PIL import Image
    os.makedirs(pic, exist_ok=True); T = []; data = {}
    for j in jobs:
        p, m = load(j); name = os.path.basename(j.rstrip('/')); data[name] = (p, m); o = m['offs']
        for li, kind in [(o.index(0), 'on')] + [(o.index(k), 'off') for k in m.get('off_layers', [120, -120])]:
            for w in windows(p[li], m['px_um']): w.update(job=name, layer=o[li], kind=kind); T.append(w)
    if not T: json.dump(dict(windows=0), open(out, 'w')); print('no windows'); return
    M = np.array([w['M'] for w in T]); R = np.array([w['R'] for w in T]); s = rankdata(M) + rankdata(R)
    for w, v in zip(T, s): w['score'] = float(v)
    on = [w for w in T if w['kind'] == 'on']; off = [w for w in T if w['kind'] == 'off']; res = dict(n_on=len(on), n_off=len(off))
    if off:
        tm, tr = [float(np.quantile([w[k] for w in off], .99)) for k in 'MR']; res.update(off_p99_M=tm, off_p99_R=tr, on_beating_both=sum(w['M'] > tm and w['R'] > tr for w in on), on_beating_M=sum(w['M'] > tm for w in on), on_beating_R=sum(w['R'] > tr for w in on),
                                                                                       off_beating_both_of_own_p99=sum(w['M'] > tm and w['R'] > tr for w in off))
    res['M_on_median'], res['M_off_median'] = [float(np.median([w['M'] for w in L])) if L else None for L in (on, off)]; res['R_on_median'], res['R_off_median'] = [float(np.median([w['R'] for w in L])) if L else None for L in (on, off)]
    on.sort(key=lambda w: -w['score']); res['top'] = on[:ntop]; res['all'] = sorted(T, key=lambda w: -w['score']); json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'all'}, indent=1))
    for i, w in enumerate(on[:ntop]):
        p, m = data[w['job']]; W = int(round(WIN_MM * 1000 / m['px_um'])); sl = np.s_[w['r']:w['r'] + W, w['c']:w['c'] + W]; o = m['offs']
        g, (lo, hi) = gray(p[o.index(0)][sl]); Image.fromarray(g).resize((2 * W, 2 * W), Image.BICUBIC).save(f'{pic}/top{i + 1:02d}_{w["job"]}_r{w["r"]}_c{w["c"]}.jpg', quality=82)
        order = [-120, -48, -24, -12, 0, 12, 24, 48, 120]; tiles = [Image.fromarray(gray(p[o.index(k)][sl], lo, hi)[0]).resize((W // 2, W // 2), Image.BILINEAR) for k in order if k in o]
        S = Image.new('L', ((W // 2 + 4) * len(tiles), W // 2));
        for k, t in enumerate(tiles): S.paste(t, (k * (W // 2 + 4), 0))
        S.save(f'{pic}/top{i + 1:02d}_{w["job"]}_depth.jpg', quality=75)
    for name, (p, m) in data.items():                                    # overview of the whole piece, on-sheet and one off-sheet layer side by side, same grey scale
        o = m['offs']; a = p[o.index(0)]; f = max(1, int(np.ceil(max(a.shape) / 1400))); g, (lo, hi) = gray(a[::f, ::f]); g2 = gray(p[o.index(120)][::f, ::f], lo, hi)[0]
        Image.fromarray(np.concatenate([g, np.zeros((g.shape[0], 6), np.uint8), g2], 1)).save(f'{pic}/overview_{name}.jpg', quality=75)

def selftest():
    rng = np.random.default_rng(0); px = 19.2; h, w = 1200, 900; yy, xx = np.mgrid[:h, :w]
    lines = (np.sin(2 * np.pi * yy * px / 5500.) > .6) & (rng.random((h, w)) < 2) ; strokes = lines & (np.sin(2 * np.pi * xx * px / 700.) > 0)
    text = np.where(strokes, .6, .1) + rng.normal(0, .15, (h, w)); blank = .1 + rng.normal(0, .15, (h, w))
    wt, wb = windows(text.astype(np.float32), px), windows(blank.astype(np.float32), px); assert len(wt) == 2 * 1 or len(wt) > 0
    rt, rb = np.array([x['R'] for x in wt]), np.array([x['R'] for x in wb]); assert rt.min() > .8 and rb.max() < .5, (rt, rb)
    t90 = windows(text.T.astype(np.float32).copy(), px); assert min(x['R'] for x in t90) > .8                       # either direction
    ink = strokes; sup = np.ones((h, w), bool); c = classes(ink, sup, px); g = c > 0; a = auc(text[g], c[g] == 1); assert a > .95, a
    k = int(round(2000 / px)); cs = classes(shift(ink, k, k), shift(sup, k, k), px); g = cs > 0; a2 = auc(text[g], cs[g] == 1)
    assert abs(auc(blank[c > 0], c[c > 0] == 1) - .5) < .02; assert shift(ink, 3, -2)[5, 5] == ink[2, 7]
    hole = text.astype(np.float32).copy(); hole[:, :300] = np.nan; assert all(x['valid'] >= .7 for x in windows(hole, px))
    print('score ok: text R %.2f to %.2f, blank R max %.2f, AUC %.3f, shifted labels %.3f (a text page shifted by 2 mm is not chance: lines)' % (rt.min(), rt.max(), rb.max(), a, a2))

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'control': control(a[1], a[2], a[3])
    elif a[0] == 'rank': rank(a[1], a[2], int(a[3]), a[4:])
    elif a[0] == 'selftest': selftest()
