"""Once a second: memory of a process tree (sum of PSS, largest RSS), free disk. python watch.py PID OUT.csv"""
import os, sys, time
root, out = int(sys.argv[1]), open(sys.argv[2], 'w', buffering=1)
t0 = time.time()
top = [0, 0]
out.write('s,pss_mb,max_rss_mb,procs,avail_mb,disk_free_gb\n')
while os.path.exists(f'/proc/{root}'):
    kids = {}
    for p in os.listdir('/proc'):
        if p.isdigit():
            try:
                kids.setdefault(int(open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()[1]), []).append(int(p))
            except OSError:
                pass
    todo, all_ = [root], []
    while todo:
        p = todo.pop(); all_.append(p); todo += kids.get(p, [])
    pss = rss = 0
    for p in all_:
        try:
            for l in open(f'/proc/{p}/smaps_rollup'):
                if l.startswith('Pss:'): pss += int(l.split()[1])
                if l.startswith('Rss:'): rss = max(rss, int(l.split()[1]))
        except OSError:
            pass
    av = next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable'))
    v = os.statvfs('.')
    out.write(f'{time.time()-t0:.0f},{pss//1024},{rss//1024},{len(all_)},{av//1024},{v.f_bavail*v.f_frsize/1e9:.1f}\n')
    time.sleep(1)
