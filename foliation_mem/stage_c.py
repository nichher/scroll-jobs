"""One stage of the whole scroll on the files in WORK: python stage_c.py WORK solve | surface FIRST LAST"""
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
        s.solve()
    else:
        for k in range(int(sys.argv[3]), min(int(sys.argv[4]), s.n - 1) + 1):
            t = time.time()
            s.surface(k)
            s.log(f'{k}: surface in {time.time() - t:.0f} s, peak {probe.status()[1]:.0f} MB')
