"""Relations of some slabs with memory by stage: python relate_one.py WORK SLAB ... (hand -1)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe

if __name__ == '__main__':
    if os.environ.get('PROBE'):
        probe.install()
    from foliation import io
    from foliation.scroll import Scroll
    s = Scroll(os.environ['P'], (3072, 2048, 1280), (4864, 2816, 3712), io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), sys.argv[1], hand=-1)
    for k in map(int, sys.argv[2:]):
        t = time.time()
        s.save(f'relations{k:03d}.npz', **s.relate(k))
        print(k, round(time.time() - t), 's, peak', probe.status()[1], 'MB', flush=True)
