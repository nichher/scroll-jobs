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

if __name__ == '__main__':
    a, b = int(sys.argv[2]), int(sys.argv[3])
    s = whole(sys.argv[1])
    b = min(b, s.n - 1)
    miss = s.missing
    s.missing = lambda kind: [k for k in miss(kind) if a - 1 <= k <= b + 1]
    s.extract()
    if s.axis.hand is None:  # no HAND given: found once from the inner wraps, then kept in region.json
        s.direction()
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
