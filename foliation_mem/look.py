"""Slices of prediction and CT, reduced, to see what lies at the ends of the scan."""
import json, os, sys
sys.path.insert(0, os.environ['SRC'])
import numpy as np
from PIL import Image
from foliation.io import Volume
B = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
v = json.load(open(os.environ['SRC'] + '/bench/windows.json'))['volumes']['PHerc0139']
a, b = Volume(os.environ['P']), Volume(f'{B}PHerc0139/volumes/{v["id"]}-{v["scan"]}-masked.zarr', '3')
print(a.shape, b.shape); os.makedirs('look', exist_ok=True)
rows = []
for z in (100, 400, 700, 900, 1400, 1700, 3000, 20600):
    p = a.read((z, 0, 0), (z + 1, *a.shape[1:]))[0] > 0
    n = 16; h = [s // n * n for s in p.shape]
    q = p[:h[0], :h[1]].reshape(h[0] // n, n, h[1] // n, n).mean((1, 3))
    c = b.read((z // 8, 0, 0), (z // 8 + 1, *b.shape[1:]))[0].astype(float)[::2, ::2]
    print(z, 'foreground share', round(float(p.mean()), 4), 'CT nonzero share', round(float((c > 0).mean()), 4), 'CT mean where nonzero', round(float(c[c > 0].mean()), 1) if (c > 0).any() else None, flush=True)
    im = np.hstack([np.clip(q * 400, 0, 255), np.clip(c / max(np.percentile(c, 99.5), 1) * 255, 0, 255)[:q.shape[0], :q.shape[1]]]).astype(np.uint8)
    rows.append(im)
w = min(r.shape[1] for r in rows); g = [r[:, :w] for r in rows]
Image.fromarray(np.vstack([np.hstack(g[i:i + 2]) for i in range(0, len(g), 2)])).save('look/look.png')
