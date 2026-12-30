"""Whole scroll, one part of the slabs: python part_c.py WORK FIRST LAST. Patches of FIRST-1 .. LAST+1, relations of FIRST .. LAST."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe
from foliation import io
from foliation.scroll import Scroll

# The scroll: PHerc0139 unless the environment says otherwise.
#   P     surface prediction (set in common.sh)       SIZE  "z,y,x" voxels of that volume
#   AXIS  file with the scroll's axis (umbilicus)     HAND  1 or -1; empty = found from the inner wraps
BOX = (0, 0, 0), tuple(map(int, os.environ.get('SIZE', '20974,6621,6621').split(',')))
AXIS = os.environ.get('AXIS') or os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'
HAND = int(os.environ['HAND']) if os.environ.get('HAND') else (None if os.environ.get('SIZE') else -1)

def whole(work, **k):
    return Scroll(os.environ['P'], *BOX, io.load_umbilicus(AXIS), work, hand=HAND, workers=int(os.environ.get('WORKERS', 4)), tidy=True, **k)

def wide(s, b=0.05):
    """The direction of winding slab by slab, for the log: nine slabs, inner part of 1280 and of 2560 voxels half width."""
    import numpy as np
    import foliation.scroll as M
    for half in (1280, 2560):
        tot = {1: 0.0, -1: 0.0}
        for k in sorted({int(round(x)) for x in np.linspace(1, s.n - 2, 9)}):
            z = s.slab * k, min(s.slab * (k + 1), s.shape[0])
            c = s.axis.centre(np.array([sum(z) / 2]))[0, 1:]
            lo, hi = np.maximum(c - half, 0).astype(int), np.minimum(c + half, s.shape[1:]).astype(int)
            p = s.load('patches', k)
            if (hi <= lo).any() or not ((p['C'][:, 1:] >= lo) & (p['C'][:, 1:] < hi)).all(1).any():
                continue
            E = {}
            for h in (1, -1):
                r = s.relate(k, h, box=(lo, hi))
                q = M.Joint((k,), lambda _: r, lambda _: p, (96, 48), None).problem(1.0, b)
                E[h] = float(q.energy(q.solve())); tot[h] += E[h]
            s.log(f'winding, half {half}, slab {k}: +1 {E[1]:.1f}, -1 {E[-1]:.1f}, better {min(E, key=E.get):+d} by {100 * (max(E.values()) / max(min(E.values()), 1) - 1):.2f}%')
        s.log(f'winding, half {half}, all: +1 {tot[1]:.1f}, -1 {tot[-1]:.1f}, better {min(tot, key=tot.get):+d} by {100 * (max(tot.values()) / max(min(tot.values()), 1) - 1):.2f}%')


if __name__ == '__main__':
    a, b = int(sys.argv[2]), int(sys.argv[3])
    s = whole(sys.argv[1])
    b = min(b, s.n - 1)
    miss = s.missing
    s.missing = lambda kind: [k for k in miss(kind) if a - 1 <= k <= b + 1]
    s.extract()
    if s.axis.hand is None:  # no HAND given: found once from the inner wraps, then kept in region.json
        try:
            s.direction()
        except ValueError as e:  # three slabs did not settle it: ask more slabs and a wider inner part, and say what each one answers
            s.log(str(e)); wide(s); raise
    for k in range(a, b + 1):
        if os.environ.get('RESUME') and os.path.exists(s.file(f'relations{k:03d}.npz')):
            continue
        t = time.time()
        s.save(f'relations{k:03d}.npz', **s.relate(k))
        s.log(f'{k}: relations in {time.time() - t:.0f} s, peak {probe.status()[1]:.0f} MB')
    for k in range(max(a - 1, 0), min(b + 2, s.n)):
        if a <= k <= b:
            p = s.load('patches', k)
            s.save(f'patches{k:03d}.npz', **{e: p[e] for e in ('C', 'N', 'cnt')})
        else:
            os.remove(s.file(f'patches{k:03d}.npz'))
