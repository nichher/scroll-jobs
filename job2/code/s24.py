"""s24.py PIECES.npz OUTDIR OPTDIR CKPT [stride=128] [shuf=0|1] [only=a,b]    read traced pieces with the team's 2.4 um reader (scrollprize/ink_canonical_2um), both layer orders.
Same recipe as peek/witness24.py (62 layers one voxel apart, tile 256, clip 200, Hann), made faster: chunks come straight from the public bucket into memory, both orders are cut from one 63-layer render.
PIECES.npz (select_.py): meta (json) + per piece <id>/F node grid (H,W,3) xyz in fine voxels, already laid out (rows along the axis, columns to the right seen from the axis), <id>/g good cells, sign in meta = mesh normal (d row x d col) times sign points away from the axis.
OUT <id>_<out|in|out_shuf|in_shuf>.npy : u8, 19.2 um per pixel, 0 = no value"""
import sys, os, json, time, threading
import numpy as np
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import urllib.request, urllib.error
S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; VOLS = {'p4': 'PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr', 't139': 'PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr', '841': 'PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr', '1203': 'PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr'}
K, T, C0 = 62, 256, 31
T0 = time.time()
def log(*a): print('%6.0fs' % (time.time() - T0), *a, flush=True)
class Vol:
    """raw 128^3 chunks from the bucket, last `cap` kept in memory; each chunk is fetched once at a time"""
    def __init__(s, key, cap):
        s.key, _, lv = key.partition('@'); s.lv = lv or '0'; z = json.loads(s.http('/%s/.zarray' % s.lv)); s.bl = z['compressor'] is not None; assert z['chunks'] == [128] * 3 and z['dimension_separator'] == '/'; s.shape = np.array(z['shape']); s.cap = cap; s.d = OrderedDict(); s.l = threading.Lock(); s.ex = ThreadPoolExecutor(160); s.n = 0
    def http(s, p):
        for t in range(9):
            try: return urllib.request.urlopen(S3 + s.key + p, timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return None
            except Exception: pass
            time.sleep(min(1.5 ** t, 15))
        raise RuntimeError(p)
    def _one(s, c):
        b = s.http(('/' + s.lv + '/%d/%d/%d') % c); s.n += 1; 
        if b is None: return None
        if s.bl: import blosc2; b = blosc2.decompress(b)
        return np.frombuffer(b, np.uint8).reshape(128, 128, 128)
    def want(s, lo, hi):
        R = []
        with s.l:
            for c in np.ndindex(*((hi - 1) // 128 - lo // 128 + 1)):
                c = tuple(int(v) for v in np.array(c) + lo // 128); f = s.d.pop(c, None)
                if f is None: f = s.ex.submit(s._one, c)
                s.d[c] = f; R.append((c, f))
            while len(s.d) > s.cap: s.d.popitem(last=False)
        return R
    def block(s, lo, hi):
        out = np.zeros(tuple(hi - lo), np.uint8)
        for c, f in s.want(lo, hi):
            b = f.result()
            if b is None: continue
            o = np.array(c) * 128; a = np.maximum(lo, o); e = np.minimum(hi, o + 128); out[tuple(slice(i, j) for i, j in zip(a - lo, e - lo))] = b[tuple(slice(i, j) for i, j in zip(a - o, e - o))]
        return out
def node_normals(F, v):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import peek; return peek.node_normals(F, v)
def bil(A, r, c):
    H, W = A.shape[:2]; i = np.clip(np.floor(r).astype(int), 0, H - 2); j = np.clip(np.floor(c).astype(int), 0, W - 2); a = (r - i)[..., None]; b = (c - j)[..., None]; return A[i, j] * (1 - a) * (1 - b) + A[i + 1, j] * a * (1 - b) + A[i, j + 1] * (1 - a) * b + A[i + 1, j + 1] * a * b
def starts(n, st): return sorted(set(list(range(0, max(n - T, 0) + 1, st)) + [max(n - T, 0)]))
def main(pieces, out, opt, ckpt, *kv):
    import torch, torch.nn.functional as tF
    kw = dict(a.split('=') for a in kv); st = int(kw.get('stride', 128)); shuf = kw.get('shuf', '0') == '1'; os.makedirs(out, exist_ok=True); sys.path.insert(0, opt); import model_resnet3d_3d_decoder as MD
    ld = torch.load; MD.torch.load = lambda p, map_location=None, weights_only=False, **k: ld(p, map_location=map_location, weights_only=True); dev = torch.device('cuda'); model = MD.load_model(ckpt, dev, num_frames=K); model.eval(); torch.backends.cudnn.benchmark = True
    Z = np.load(pieces); meta = json.loads(str(Z['meta'])); vols = {}; hann = np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32) + 1e-3; hg = torch.from_numpy(hann).to(dev); perm = torch.from_numpy(np.random.default_rng(17).permutation(K)).to(dev); vs = kw['vars'].split(',') if 'vars' in kw else ['out', 'in'] + (['out_shuf', 'in_shuf'] if shuf else []); so = lambda q: int(q.split('@')[1].split('_')[0]) if '@' in q else 0; EX = max(abs(so(q)) for q in vs); cpu = ThreadPoolExecutor(12); ks = torch.arange(-C0 - EX, C0 + EX + 1, device=dev).float()
    done = 0; tt = 0
    for m in meta:
        pid = m['id']; vs_ = [v for v in vs if not os.path.exists(f'{out}/{pid}_{v}.npy')]
        if not vs_ or ('only' in kw and pid not in kw['only'].split(',')): continue
        V = vols.setdefault(m['scroll'], None) or Vol(VOLS[m['scroll']], int(kw.get('cap', 9000))); vols[m['scroll']] = V; X = Z[pid + '/F'].astype(np.float64); g = Z[pid + '/g']; v = np.isfinite(X).all(-1); X = np.where(v[..., None], X, 0); N, mk = node_normals(X, v); N = N * m['sign']; H, W = g.shape; Q = int(m['q']); Ho, Wo = H * Q, W * Q
        acc = {q: torch.zeros((Ho, Wo), device=dev) for q in vs_}; ws = torch.zeros((Ho, Wo), device=dev); L = [(y, x) for y in starts(Ho, st) for x in starts(Wo, st) if g[y // Q:(y + T - 1) // Q + 1, x // Q:(x + T - 1) // Q + 1].any()]
        def prep(yx):
            y, x = yx; a, b = np.meshgrid(np.arange(y, y + T), np.arange(x, x + T), indexing='ij'); ins = (a < Ho) & (b < Wo); o = ins & g[np.minimum(a, Ho - 1) // Q, np.minimum(b, Wo - 1) // Q]
            if o.mean() < .02: return None
            r, c = (np.minimum(a, Ho - 1) + .5) / Q, (np.minimum(b, Wo - 1) + .5) / Q; p = bil(X, r, c)[..., ::-1]; n = bil(N, r, c)[..., ::-1]; n = n / np.maximum(np.linalg.norm(n, axis=-1), 1e-9)[..., None]; q = p[o]; lo = np.maximum(np.floor(q.min(0)).astype(int) - 34 - EX, 0); hi = np.minimum(np.ceil(q.max(0)).astype(int) + 35 + EX, V.shape)
            if ((hi - lo) <= 1).any() or (hi - lo).prod() > 3e8: return 'big'
            return y, x, o, torch.from_numpy((p - lo).astype(np.float32)), torch.from_numpy(n.astype(np.float32)), torch.from_numpy(V.block(lo, hi))
        batch = []
        def flush():
            if not batch: return
            with torch.inference_mode(), torch.autocast('cuda'): y_ = torch.sigmoid(model.forward(torch.stack([b[0] for b in batch])[:, None]).float())
            y_ = tF.interpolate(y_, size=(T, T), mode='bilinear', align_corners=False)[:, 0]
            for (_, q, y, x), p in zip(batch, y_): h, w = min(T, Ho - y), min(T, Wo - x); acc[q][y:y + h, x:x + w] += p[:h, :w] * hg[:h, :w]
            batch.clear()
        t1 = time.time(); nt = big = 0; futs = []; it = iter(L)
        import itertools
        for yx in itertools.islice(it, 60): futs.append(cpu.submit(prep, yx))
        while futs:
            r = futs.pop(0).result()
            for yx in itertools.islice(it, 1): futs.append(cpu.submit(prep, yx))
            if r is None: continue
            if r == 'big': big += 1; continue
            y, x, o, p, n, blk = r; blk = blk.to(dev, non_blocking=True).float()[None, None]; size = torch.tensor(blk.shape[2:], dtype=torch.float32, device=dev); p = p.to(dev); n = n.to(dev); ot = torch.from_numpy(o).to(dev)
            gr = (2 * (p[None] + ks[:, None, None, None] * n[None]) / (size - 1) - 1).flip(-1)[None]; lay = (tF.grid_sample(blk, gr, mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0] * ot[None]).clamp(0, 200) / 200.      # layer k at k - 31 voxels along the outward normal
            def cut(q):      # out: +31 .. -30, in: -31 .. +30 voxels along the outward normal, around the surface moved by @k voxels outward (as witness24)
                b = lay[EX + so(q):EX + so(q) + 2 * C0 + 1]; return b.flip(0)[:K] if q.startswith('out') else b[:K]
            for q in vs_:
                l = cut(q); batch.append((l[perm] if 'shuf' in q else l, q, y, x))
                if len(batch) >= int(kw.get('bs', 8)): flush()
            h, w = min(T, Ho - y), min(T, Wo - x); ws[y:y + h, x:x + w] += hg[:h, :w]; nt += 1
        flush(); okp = np.repeat(np.repeat(g, Q // 8, 0), Q // 8, 1)
        for q in vs_:
            mp = tF.avg_pool2d((acc[q] / ws.clamp_min(1e-6))[None, None], 8)[0, 0].cpu().numpy(); np.save(f'{out}/{pid}_{q}.tmp.npy', np.where(okp, 1 + np.rint(254 * np.clip(mp, 0, 1)), 0).astype(np.uint8)); os.replace(f'{out}/{pid}_{q}.tmp.npy', f'{out}/{pid}_{q}.npy')
        done += m['cm2']; tt += nt; log('PIECE', m['n'], '%.2f cm2' % m['cm2'], 'tiles', nt, 'too big', big, '%.0f s' % (time.time() - t1), '%.4f s per tile and variant' % ((time.time() - t1) / max(nt, 1) / len(vs_)), '| all %.1f cm2, chunks %d' % (done, V.n))
    log('S24 DONE')
if __name__ == '__main__': main(*sys.argv[1:])
