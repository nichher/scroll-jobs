"""Patches of some slabs of a region: python extract.py WORK Z Y X NZ NY NX SLAB SLAB ..."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foliation import io
from foliation.scroll import Scroll

if __name__ == '__main__':
    v = [int(a) for a in sys.argv[2:]]
    s = Scroll(os.environ['P'], v[:3], v[3:6], io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), sys.argv[1], workers=4, second=(os.environ['SECOND'], '0') if os.environ.get('SECOND') else None)
    miss = s.missing
    s.missing = lambda kind: [k for k in miss(kind) if k in v[6:]]
    s.extract()
