"""A2: the team's public 2.4 um flat reader (scrollprize/ink_canonical_2um, ResNet-152 3D + 3D decoder) on OUR render of the 2.4 um scan.
  witness24.py fetch JOB VOLDIR                         CT chunks around the surface (+-PAD voxels, default 96)
  witness24.py run JOB VOLDIR OPTDIR CKPT LIFTDIR VARIANTS [STRIDE]
Recipe as villa ink-detection/optimized_inference (commit 54e1f07) says for this checkpoint: 62 layers one voxel apart centred on the surface, tile 256,
stride 128, values clipped to 200 and divided by 200, sigmoid, Hann blending. The render is ours: pixel = one 2.4 um voxel, trilinear, along our normals.
VARIANTS (comma list): out = first layer on the far side from the scroll axis; in = first layer on the axis side; off+ / off- = surface moved 120 um;
shuf = the 62 layers in a fixed random order; o<um> = surface moved by that many um along the outward normal (e.g. out:o-240). off and shuf use the layer order named by a prefix, e.g. out:off+ .
Image layout as in witness.py (rows along the axis, seen from the axis). Output JOB/c24_<variant>.npy on the grid of the stos map (8 x 8 mean), u8 code."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peek, witness
from peek import log
K, T, C0 = 62, 256, 31

def nodes(m):
    """nodes in fine voxels (xyz), validity, node coordinate of fine pixel k along rows / columns"""
    if m['scroll'] == 'PHerc0841': X, v = peek.mesh(peek.P841 + 'mesh/20260220213127-on-20260319124803-2.403um.tifxyz/'); f = lambda k: k / 20.
    elif m['scroll'] in peek.SEGS: s = peek.SEGS[m['scroll']]; X, v = peek.mesh(s['seg'] + s['mesh']); f = lambda k: k / 20.
    else:
        X, v = peek.mesh(f'PHerc1203/segments/raw/{m["surface"]}/'); A = np.linalg.inv(np.vstack([peek.M1203, [0, 0, 0, 1]])); X = np.where(v[..., None], X @ A[:3, :3].T + A[:3, 3], -1); f = lambda k: (k / 4. - .375) / 20.
    return X, v, f

def fetch(job, vol, pad=96):
    from concurrent.futures import ThreadPoolExecutor
    P, ok, m = peek.points(job); key = peek.VOLS[m['scroll']]; d = f'{vol}/{m["scroll"]}/0'; os.makedirs(d, exist_ok=True); z = peek.get(key + '/0/.zarray'); open(d + '/.zarray', 'wb').write(z); sh = json.loads(z)['shape']
    q = P[m['offs'].index(0)][ok]; C = np.unique(np.concatenate([np.floor((q + pad * (np.array(e) * 2 - 1)) / 128).astype(np.int64) for e in np.ndindex(2, 2, 2)]), axis=0)
    C = [tuple(c) for c in C if min(c) >= 0 and all(c[k] * 128 < sh[k] for k in range(3))]; log(job, 'chunks', len(C), '%.1f GB' % (len(C) * 2.097e-3))
    def one(c):
        f = f'{d}/{c[0]}/{c[1]}/{c[2]}'
        if os.path.exists(f) or os.path.exists(f + '.none'): return 0
        os.makedirs(os.path.dirname(f), exist_ok=True); b = peek.get(f'{key}/0/{c[0]}/{c[1]}/{c[2]}', missing_ok=True)
        if b is None: open(f + '.none', 'w').close(); return 0
        open(f + '.part', 'wb').write(b); os.rename(f + '.part', f); return 1
    with ThreadPoolExecutor(96) as ex: n = sum(ex.map(one, C))
    log(job, 'FETCH24 DONE new', n)

def run(job, vol, opt, ckpt, lift, variants, stride=128):
    import torch, torch.nn.functional as F
    peek.shim(os.path.dirname(os.path.abspath(__file__))); from vesuvius.ink_detection.stos.data import try_open_raw_zarr
    sys.path.insert(0, opt); import model_resnet3d_3d_decoder as MD
    ld = torch.load
    def safe(path, map_location=None, weights_only=False, **k):
        try: return ld(path, map_location=map_location, weights_only=True)
        except Exception as e: log('weights_only=True refused (%s); loading the Lightning checkpoint the way villa does' % str(e)[:120]); return ld(path, map_location=map_location, weights_only=False)
    MD.torch.load = safe; dev = torch.device('cuda'); model = MD.load_model(ckpt, dev, num_frames=K); model.eval()
    m = json.load(open(job + '/meta.json')); okj = np.load(job + '/ok.npy'); r0, r1, c0, c1 = m['box']; X, v, f = nodes(m); N, mk = peek.node_normals(X, v); mk &= np.linalg.norm(N, axis=-1) > 0
    P9, n9, ok9, _ = witness.surface9(job); _, _, _, rec = witness.orient(P9, n9, ok9, witness.umbilicus(m['scroll'], lift))
    sgn = -1.0 if rec['flipped_normal'] else 1.0; log(job, 'layout', rec); V = try_open_raw_zarr(f'{vol}/{m["scroll"]}', 0); assert V is not None
    h, w = (r1 - r0) * 8, (c1 - c0) * 8; Ho, Wo = (w, h) if rec['transposed'] else (h, w); perm = np.random.default_rng(17).permutation(K)
    hann = np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32) + 1e-3; ys = sorted(set(list(range(0, max(Ho - T, 0) + 1, stride)) + [max(Ho - T, 0)])); xs = sorted(set(list(range(0, max(Wo - T, 0) + 1, stride)) + [max(Wo - T, 0)]))
    spec = []
    for s in variants.split(','):
        o, _, k = s.partition(':'); k = k or o; spec.append((s, -1.0 if o == 'out' else 1.0, (float(k[1:]) / peek.FUM if k[:1] == 'o' and k[1:].lstrip('-').isdigit() else {'off+': 120 / peek.FUM, 'off-': -120 / peek.FUM}.get(k, 0.0)), k == 'shuf'))   # direction of layer index along the outward normal
    bpad = int(max(abs(q[2]) for q in spec)) + 40
    acc = {s[0]: np.zeros((Ho, Wo), np.float32) for s in spec}; ws = np.zeros((Ho, Wo), np.float32); okO = np.zeros((Ho, Wo), bool); nt = 0; t0 = time.time(); batch = []
    def flush():
        if not batch: return
        x = torch.stack([b[0] for b in batch]);
        with torch.inference_mode(), torch.autocast('cuda'):
            y = torch.sigmoid(model.forward(x).float())
        y = F.interpolate(y, size=(T, T), mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
        for (_, name, sl), p in zip(batch, y): acc[name][sl] += p[:sl[0].stop - sl[0].start, :sl[1].stop - sl[1].start] * hann[:sl[0].stop - sl[0].start, :sl[1].stop - sl[1].start]
        batch.clear()
    for y in ys:
        for x in xs:
            a, b = np.meshgrid(np.arange(y, y + T), np.arange(x, x + T), indexing='ij'); ins = (a < Ho) & (b < Wo); bb = (Wo - 1 - b) if rec['mirrored'] else b; r, c = (bb, a) if rec['transposed'] else (a, bb)
            rr, cc = np.clip(r, 0, h - 1), np.clip(c, 0, w - 1); o = ins & okj[rr // 8, cc // 8]
            if o.mean() < .02: continue
            p, o1 = peek.bilin(X, v, f(8 * r0 + rr + .0), f(8 * c0 + cc + .0)); n, o2 = peek.bilin(N, mk, f(8 * r0 + rr + .0), f(8 * c0 + cc + .0)); o &= o1 & o2
            if o.mean() < .02: continue
            n = sgn * n / np.maximum(np.linalg.norm(n, axis=-1), 1e-9)[..., None]; pz = p[..., ::-1]; nz = n[..., ::-1]; q = pz[o]; lo = np.maximum(np.floor(q.min(0)).astype(int) - bpad, 0); hi = np.minimum(np.ceil(q.max(0)).astype(int) + bpad + 1, np.array(V.shape))
            if (hi - lo).prod() > 6e8: log('tile skipped: block too large', (hi - lo).tolist()); continue
            blk = torch.from_numpy(V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).to(dev).float()[None, None]; size = torch.tensor(blk.shape[2:], dtype=torch.float32, device=dev)
            pt = torch.from_numpy(pz - lo).float().to(dev); nt_ = torch.from_numpy(nz.copy()).float().to(dev); ot = torch.from_numpy(o).to(dev); sl = (slice(y, min(y + T, Ho)), slice(x, min(x + T, Wo)))
            for name, dirn, off, shuf in spec:
                kk = (dirn * (torch.arange(K, device=dev).float() - C0) + off)[:, None, None, None]; g = (2 * (pt[None] + kk * nt_[None]) / (size - 1) - 1).flip(-1)[None]
                lay = F.grid_sample(blk, g, mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0] * ot[None]
                if shuf: lay = lay[torch.from_numpy(perm).to(dev)]
                batch.append(((lay.clamp(0, 200) / 200.)[None], name, sl))
                if len(batch) >= 8: flush()
            ws[sl] += hann[:sl[0].stop - y, :sl[1].stop - x]; okO[sl] |= o[:sl[0].stop - y, :sl[1].stop - x]; nt += 1
            if nt % 200 == 0: log(job, 'tiles', nt, 'of at most', len(ys) * len(xs), '%.2f s per tile' % ((time.time() - t0) / nt))
    flush()
    for name in acc:
        mp = witness.undo(np.where(okO & (ws > 0), acc[name] / np.maximum(ws, 1e-6), np.nan), rec); bq = mp.reshape(r1 - r0, 8, c1 - c0, 8)
        with np.errstate(invalid='ignore'): cnt = np.isfinite(bq).sum((1, 3)); mp2 = np.where(cnt >= 32, np.nansum(bq, (1, 3)) / np.maximum(cnt, 1), np.nan)
        np.save(f'{job}/c24_{name.replace(":", "_")}.npy', np.where(np.isfinite(mp2), 1 + np.rint(254 * np.clip(mp2, 0, 1)), 0).astype(np.uint8))
    json.dump(dict(layout=rec, tiles=nt, variants=variants, stride=stride, perm=perm.tolist(), seconds=time.time() - t0), open(f'{job}/c24_{variants.replace(":", "_").replace(",", "-")}.json', 'w')); log(job, 'RUN24 DONE', variants, 'tiles', nt)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'fetch': fetch(a[1], a[2], int(a[3]) if len(a) > 3 else 96)
    else: run(a[1], a[2], a[3], a[4], a[5], a[6], int(a[7]) if len(a) > 7 else 128)
