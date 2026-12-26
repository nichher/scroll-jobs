"""Window scores for the 2.4 um reader maps, chosen on KNOWN TEXT ONLY (PHerc0841). u8 maps on the 19 um grid.
cands(win, px) -> dict of candidate scores for one window (float map, nan = no value)."""
import numpy as np
from scipy import ndimage as nd
import score
def cands(w, px):
    g = np.isfinite(w); p = np.where(g, w, 0); n = max(int(g.sum()), 1); b = (p > .5) & g; d = nd.distance_transform_edt(b) * px
    lab, k = nd.label(b); out = dict(M=float(p.sum() / n), COV=float(b.sum() / n), R=score.row_score(w, px))
    # strokes: connected pieces of p > 0.5 that are long and thin: largest half-width 60 to 350 um, bounding box at least 0.8 mm long
    S = 0.0; NS = 0
    if k:
        mx = nd.maximum(d, lab, np.arange(1, k + 1)); ar = nd.sum(b, lab, np.arange(1, k + 1)); sl = nd.find_objects(lab)
        for i in range(k):
            ext = max(sl[i][0].stop - sl[i][0].start, sl[i][1].stop - sl[i][1].start) * px
            if 60 <= mx[i] <= 350 and ext >= 800: S += ar[i]; NS += 1
    out['STROKE'] = float(S / n); out['NSTROKE'] = float(NS)
    # contrast: how two-valued the window is (ink maps of text are; haze is not)
    out['BIMOD'] = float(((p > .7) & g).sum() / max(((p > .3) & g).sum(), 1)) * float(b.sum() / n > .01)
    return out
def table(u, px, step_mm=4.0):
    p = np.where(u > 0, (u.astype(np.float32) - 1) / 254, np.nan); W = int(round(8000 / px)); st = int(round(step_mm * 1000 / px)); T = []
    for r in range(0, p.shape[0] - W + 1, st):
        for c in range(0, p.shape[1] - W + 1, st):
            w = p[r:r + W, c:c + W]
            if np.isfinite(w).mean() >= .7: T.append(dict(r=r, c=c, **cands(w, px)))
    return T
