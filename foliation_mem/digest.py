"""Hash of every array of every npz in WORK (not of the zip container) and of every file in OUT. python digest.py WORK OUT > file"""
import glob, hashlib, os, sys
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    if 'part' in os.path.basename(f): continue
    z = np.load(f)
    for n in sorted(z.files):
        a = z[n]
        print(os.path.basename(f), n, a.dtype, a.shape, hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:24])
if len(sys.argv) > 2:
    for d, _, fs in sorted(os.walk(sys.argv[2])):
        for n in sorted(fs):
            p = os.path.join(d, n)
            print(os.path.relpath(p, sys.argv[2]), hashlib.sha256(open(p, 'rb').read()).hexdigest()[:24])
