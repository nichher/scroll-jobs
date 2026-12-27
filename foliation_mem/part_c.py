"""Whole scroll, one part of the slabs: python part_c.py WORK FIRST LAST. Patches of FIRST-1 .. LAST+1, relations of FIRST .. LAST."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe
from foliation import io
from foliation.scroll import Scroll

BOX = (0, 0, 0), (20974, 6621, 6621)

def whole(work, **k):
    return Scroll(os.environ['P'], *BOX, io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), work, hand=-1, workers=4, tidy=True, **k)

if __name__ == '__main__':
    a, b = int(sys.argv[2]), int(sys.argv[3])
    s = whole(sys.argv[1])
    b = min(b, s.n - 1)
    miss = s.missing
    s.missing = lambda kind: [k for k in miss(kind) if a - 1 <= k <= b + 1]
    s.extract()
    for k in range(a, b + 1):
        t = time.time()
        s.save(f'relations{k:03d}.npz', **s.relate(k))
        s.log(f'{k}: relations in {time.time() - t:.0f} s, peak {probe.status()[1]:.0f} MB')
    for k in range(max(a - 1, 0), min(b + 2, s.n)):
        if a <= k <= b:
            p = s.load('patches', k)
            s.save(f'patches{k:03d}.npz', **{e: p[e] for e in ('C', 'N', 'cnt')})
        else:
            os.remove(s.file(f'patches{k:03d}.npz'))
