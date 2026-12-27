"""Scroll axis from patches alone: at every height the point that the normals of the most patches point at.

A wrap's normal points roughly at the axis. The point is found with the lines of the normals in the cross-section, weighted so that
lines that miss it count less and less (Cauchy weights), from several starts; patches that lie flat in the section are left out.
    python axis.py OUT.json SLAB_HEIGHT FILE ...   patches files named patchesKKK.npz, positions relative to origin 0"""
import json, os, re, sys
import numpy as np


def centre(C, N, cnt, scales=(800, 400, 200, 100, 60)):
    n = np.hypot(N[:, 1], N[:, 2])
    k = n > 0.8
    P, t, w = C[k][:, 1:].astype(float), np.stack([-N[k, 2], N[k, 1]], 1) / n[k, None], np.minimum(cnt[k].astype(float), 64)  # t: across the normal
    if len(P) < 500:
        return None
    b = (P * t).sum(1)
    best = None
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    for u in (0.35, 0.5, 0.65):
        for v in (0.35, 0.5, 0.65):
            c = lo + (hi - lo) * (u, v)
            for s in scales:
                for _ in range(12):
                    r = t @ c - b
                    q = w / (1 + (r / s) ** 2) / np.maximum(np.hypot(*(P - c).T), 100)  # near patches say more: angle, not distance
                    A = (t * q[:, None]).T @ t
                    c = np.linalg.solve(A + 1e-9 * np.eye(2), (t * q[:, None]).T @ b)
            r = t @ c - b
            f = float((w * (np.abs(r) < 60)).sum() / w.sum())
            if best is None or f > best[1]:
                best = c, f
    return best


if __name__ == '__main__':
    out, H, rows = sys.argv[1], int(sys.argv[2]), []
    rng = np.random.default_rng(0)
    for f in sorted(sys.argv[3:]):
        k = int(re.search(r'patches(\d+)', os.path.basename(f))[1]); z = np.load(f)
        C, N, cnt = z['C'], z['N'], z['cnt']
        for a in range(0, H, H // 2):
            m = np.nonzero((C[:, 0] >= k * H + a) & (C[:, 0] < k * H + a + H // 2))[0]
            if len(m) > 300000:
                m = rng.choice(m, 300000, replace=False)
            r = centre(C[m], N[m], cnt[m])
            if r:
                rows.append(dict(z=k * H + a + H / 4, y=float(r[0][0]), x=float(r[0][1]), share=r[1], patches=len(m)))
                print({e: round(v, 3) for e, v in rows[-1].items()}, flush=True)
    json.dump(dict(control_points=rows, note='estimated from patch normals (foliation_mem/axis.py), not checked by eye'), open(out, 'w'), indent=1)
