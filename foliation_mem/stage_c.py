"""One stage of the whole scroll on the files in WORK: python stage_c.py WORK solve | surface FIRST LAST | snap FIRST LAST | turns OUT OUT GB"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe
if __name__ == '__main__':
    if sys.argv[2] == 'solve':
        probe.install()
    from part_c import whole
    s = whole(sys.argv[1])
    if sys.argv[2] == 'solve':
        assert not s.missing('patches') and not s.missing('relations'), (s.missing('patches'), s.missing('relations'))
        import numpy as np
        for k in map(int, os.environ.get('EMPTY', '').split()):  # slabs left out: no patches, no relations
            if s.missing('patches') or s.missing('relations'):
                raise SystemExit('files missing')
            for kind in ('patches', 'relations'):
                z = s.load(kind, k)
                s.save(f'{kind}{k:03d}.npz', **{n: z[n][:0] for n in z.files})
        s.solve()
    elif sys.argv[2] == 'turns':
        import json
        from part_c import BOX
        from foliation.scroll import write_turns
        out, rows, log = sys.argv[3], [], s.log
        s.log = None
        os.makedirs(out, exist_ok=True)
        for k in s.missing('surface'):
            log(f'WARNING: no surface of slab {k}; its height stays empty')
            s.nothing(k)
        step, fill, area = map(float, os.environ.get('WRITE', '20,100,20000').split(','))  # grid spacing, largest hole closed, smallest piece kept
        log(f'writing with step {step}, fill {fill}, smallest piece {area}')
        write_turns(s, out, step, fill, area, 4, float(sys.argv[4]), log, rows)
        json.dump(dict(prediction=s.path, origin=BOX[0], size=BOX[1], optimal=bool(s.load('layers', 0)['optimal']), pieces=rows), open(out + '/turns.json', 'w'), indent=1)
        log(f'{len(rows)} surfaces of {len(set(r["turn"] for r in rows))} turns')
    elif sys.argv[2] == 'snap':  # level-set vertices onto the patches of their own wrap (more.snap), slabs FIRST to LAST
        import more
        for k in range(int(sys.argv[3]), min(int(sys.argv[4]), s.n - 1) + 1):
            if os.path.exists(s.file(f'surface{k:03d}.npz')):
                s.log(f'{k}: snapped (moved, of, mean distance) {more.snap(s, k)}')
    else:
        for k in range(int(sys.argv[3]), min(int(sys.argv[4]), s.n - 1) + 1):
            t = time.time()
            s.surface(k)
            s.log(f'{k}: surface in {time.time() - t:.0f} s, peak {probe.status()[1]:.0f} MB')
