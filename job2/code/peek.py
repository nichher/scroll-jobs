"""Step A: PHerc1203 2.4 um band with the public stos model, PHerc0841 as the control. Rules: RULES_PEEK.md.
  peek.py prep841 JOBDIR            dense surface piece (all supervised labels) on the team's 2.403 um mesh
  peek.py prep1203 NAME JOBDIR      public raw surface NAME moved to the 2.4 um scan with our gate-1 transform
  peek.py fetch JOBDIR VOLDIR       CT chunks that stos will read for JOBDIR (plain zarr v2 copy)
  peek.py onsheet JOBDIR VOLDIR     rule 4: CT brightness on the surface against 120 um off it
  peek.py stos JOBDIR VOLDIR CKPT   the public command line  stos.infer --tifxyz  with defaults
Layers are stacked vertically in one tifxyz (same windows, same code): offsets along the normal in um, OFFS below.
Layer 0 (on the sheet) and +-120 um are the frozen ones; the others are report-only."""
import sys, os, io, json, time, hashlib
import numpy as np
S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
OFFS = json.loads(os.environ.get('PEEK_OFFS', '[0, 120, -120, 12, -12, 24, -24, 48, -48]'))
FUM = 2.403
VOLS = {'PHerc0841': 'PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr', 'PHerc1203': 'PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr'}
# gate-1 transform (reg/out/transforms.json, sha256 5323aaf7): fine level-0 voxel (x, y, z) -> coarse level-0 voxel (x, y, z)
M1203 = [[0.25659448366115034, 9.869099359344213e-05, 0.00010433828436787445, -21.367625842186847],
         [-0.00011676134853577658, 0.2566584156467555, -0.00033685995130381156, 23.80770260139698],
         [-0.00011198277569983255, 0.0003450697989206067, 0.25666548434019826, 7935.325832984446]]
P841 = 'PHerc0841/segments/20260220213127-w00/'
VOLS['PHerc0814'] = 'PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr'
SEGS = {'PHerc0814': dict(seg='PHerc0814/segments/20260226000000-46527_2um_try2/', mesh='mesh/20260226000000-on-20260309142202-2.399um.tifxyz/', lab='ink-labels/2.399um-volume-20260309142202/20260918/', um=2.399)}
T0 = time.time()
def log(*a): print('%6.0fs' % (time.time() - T0), *a, flush=True)

def get(key, missing_ok=False, tries=7):
    import urllib.request, urllib.error, urllib.parse
    for t in range(tries):
        try: return urllib.request.urlopen(S3 + urllib.parse.quote(key), timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) and missing_ok: return None
            if t == tries - 1: raise
        except Exception:
            if t == tries - 1: raise
        time.sleep(1.5 ** t)

def mesh(prefix):
    import tifffile
    X = np.stack([tifffile.imread(io.BytesIO(get(prefix + c + '.tif'))) for c in 'xyz'], -1).astype(np.float64)
    return X, np.isfinite(X).all(-1) & (X[..., 2] > 0)

# ---------- geometry (numpy only; tested in test_peek.py)
def node_normals(X, v, sigma=1.5):
    """unit normals on the node grid from valid neighbours, smoothed; zero where unknown"""
    from scipy import ndimage as nd
    def diff(ax):
        a = np.roll(X, -1, ax); b = np.roll(X, 1, ax); va = np.roll(v, -1, ax); vb = np.roll(v, 1, ax)
        e = np.zeros(v.shape, bool); idx = [slice(None)] * 2; idx[ax] = 0; e[tuple(idx)] = True; e2 = np.zeros(v.shape, bool); idx[ax] = -1; e2[tuple(idx)] = True
        va &= ~e2; vb &= ~e
        d = np.where((va & vb)[..., None], (a - b) / 2, np.where((va & v)[..., None], a - X, np.where((vb & v)[..., None], X - b, 0)))
        return d, v & (va | vb)
    du, mu = diff(0); dv, mv = diff(1); n = np.cross(du, dv); m = mu & mv; l = np.linalg.norm(n, axis=-1); m &= l > 1e-6
    n = np.where(m[..., None], n / np.maximum(l, 1e-9)[..., None], 0)
    w = np.maximum(nd.gaussian_filter(m.astype(float), sigma), 1e-6); n = np.stack([nd.gaussian_filter(n[..., k], sigma) for k in range(3)], -1) / w[..., None]
    l = np.linalg.norm(n, axis=-1); return np.where((l > .3)[..., None], n / np.maximum(l, 1e-9)[..., None], 0), m

def bilin(A, v, u, w):
    """A (H,W,C) at fractional node coordinates (u rows, w columns); valid only where the four corners are valid"""
    H, W = v.shape; i = np.clip(np.floor(u).astype(int), 0, H - 2); j = np.clip(np.floor(w).astype(int), 0, W - 2); a = (u - i)[..., None]; b = (w - j)[..., None]
    ok = v[i, j] & v[i + 1, j] & v[i, j + 1] & v[i + 1, j + 1] & (u >= 0) & (u <= H - 1) & (w >= 0) & (w <= W - 1)
    out = A[i, j] * (1 - a) * (1 - b) + A[i + 1, j] * a * (1 - b) + A[i, j + 1] * (1 - a) * b + A[i + 1, j + 1] * a * b
    return out, ok

def dense(X, v, u, w, offs_vox):
    """points (L,h,w,3) and one validity (h,w): surface at node coordinates (u,w) moved by offs_vox along the unit normal"""
    N, m = node_normals(X, v); P, ok = bilin(X, v, u, w); n, okn = bilin(N, m & (np.linalg.norm(N, axis=-1) > 0), u, w)
    l = np.linalg.norm(n, axis=-1); ok &= okn & (l > .5); n = n / np.maximum(l, 1e-9)[..., None]
    return np.stack([P + o * n for o in offs_vox]), ok

def save_job(job, Pt, ok, meta):
    """Pt (L,h,w,3) xyz in fine voxels"""
    import tifffile
    os.makedirs(job + '/surf', exist_ok=True); L, h, w, _ = Pt.shape; A = np.where(ok[None, ..., None], Pt, -1).astype(np.float32).reshape(L * h, w, 3)
    for k, c in enumerate('xyz'): tifffile.imwrite(f'{job}/surf/{c}.tif', A[..., k])
    json.dump(dict(format='tifxyz', type='seg', uuid=os.path.basename(job), scale=[1.0, 1.0]), open(job + '/surf/meta.json', 'w'))
    meta.update(L=L, h=h, w=w, offs=OFFS, valid_share=float(ok.mean())); json.dump(meta, open(job + '/meta.json', 'w'), indent=1); np.save(job + '/ok.npy', ok); log('job', job, meta)

def prep841(job):
    X, v = mesh(P841 + 'mesh/20260220213127-on-20260319124803-2.403um.tifxyz/'); assert X.shape[:2] == (823, 928)
    r0, r1, c0, c1 = 0, 1672, 1284, 1910                                  # level-3 label pixels (19.224 um); holds every supervised pixel (checked from labels only)
    u, w = np.meshgrid((8 * np.arange(r0, r1) + 3.5) / 20, (8 * np.arange(c0, c1) + 3.5) / 20, indexing='ij')
    Pt, ok = dense(X, v, u, w, [o / FUM for o in OFFS]); save_job(job, Pt, ok, dict(scroll='PHerc0841', px_um=8 * FUM, box=[r0, r1, c0, c1]))

def label2d(path, level=0):
    """zarr v3, shards with blosc inner chunks -> full 2D uint8 array (from alien/run/zio.py)"""
    import blosc2
    m = json.loads(get(f'{path}/{level}/zarr.json')); H, W = m['shape']; outer = m['chunk_grid']['configuration']['chunk_shape']; c = m['codecs'][0]
    assert c['name'] == 'sharding_indexed' and [k['name'] for k in c['configuration']['codecs']] == ['bytes', 'blosc']
    inner = c['configuration']['chunk_shape']; ny, nx = outer[0] // inner[0], outer[1] // inner[1]; out = np.full((H, W), m['fill_value'], np.uint8)
    for i in range((H - 1) // outer[0] + 1):
        for j in range((W - 1) // outer[1] + 1):
            b = get(f'{path}/{level}/c/{i}/{j}', missing_ok=True)
            if b is None: continue
            n = ny * nx * 16; idx = np.frombuffer(b[-n - 4:-4], '<u8').reshape(ny, nx, 2)
            for a in range(ny):
                for q in range(nx):
                    o, sz = idx[a, q]
                    if o == 2 ** 64 - 1: continue
                    t = np.frombuffer(blosc2.decompress(b[int(o):int(o + sz)]), np.uint8).reshape(inner); y, x = i * outer[0] + a * inner[0], j * outer[1] + q * inner[1]; h, w = min(inner[0], H - y), min(inner[1], W - x)
                    if h > 0 and w > 0: out[y:y + h, x:x + w] = t[:h, :w]
    return out

def prepseg(scroll, job, labdir):
    """diagnostic: a labelled sheet of a scroll that stos was trained on; piece = the 16 x 12 mm box (either way round) with most supervised pixels"""
    s = SEGS[scroll]; X, v = mesh(s['seg'] + s['mesh']); os.makedirs(labdir, exist_ok=True); L = {}
    for n in ('inklabels', 'supervision'): L[n] = label2d(s['seg'] + s['lab'] + n + '.zarr', 3); np.save(f'{labdir}/{n}3.npy', L[n])
    S = L['supervision'] > 127; log(scroll, 'mesh', X.shape, 'labels L3', S.shape, 'supervised px', int(S.sum())); assert abs(S.shape[0] * 8 / 20 - X.shape[0]) <= 2 and abs(S.shape[1] * 8 / 20 - X.shape[1]) <= 2
    ii = np.cumsum(np.cumsum(np.pad(S.astype(np.int64), ((1, 0), (1, 0))), 0), 1); best = None
    for hh, ww in ((832, 624), (624, 832)):
        hh, ww = min(hh, S.shape[0]), min(ww, S.shape[1]); t = ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]; k = np.unravel_index(t.argmax(), t.shape)
        if best is None or t.max() > best[0]: best = (int(t.max()), int(k[0]), int(k[0]) + hh, int(k[1]), int(k[1]) + ww)
    n, r0, r1, c0, c1 = best; log('box', best[1:], 'holds supervised px', n, 'of', int(S.sum()))
    u, w = np.meshgrid((8 * np.arange(r0, r1) + 3.5) / 20, (8 * np.arange(c0, c1) + 3.5) / 20, indexing='ij')
    Pt, ok = dense(X, v, u, w, [o / s['um'] for o in OFFS]); save_job(job, Pt, ok, dict(scroll=scroll, px_um=8 * s['um'], box=[r0, r1, c0, c1]))

def prep1203(name, job):
    X, v = mesh(f'PHerc1203/segments/raw/{name}/'); A = np.linalg.inv(np.vstack([M1203, [0, 0, 0, 1]])); zc = X[..., 2][v]
    z0, z1 = float(zc.min()), float(zc.max()); share = (min(z1, 11823.6) - max(z0, 7938.4)) / (z1 - z0); log(name, 'coarse z', z0, z1, 'share of z range in band', round(share, 3))
    assert share >= .5 or os.environ.get('PEEK_ANYSHARE') == '1', 'rule 4: z range less than half inside the band'   # A2 wide search takes the in-band part of any surface
    F = np.where(v[..., None], X @ A[:3, :3].T + A[:3, 3], -1)                # nodes in fine voxels
    H, W = v.shape; u, w = np.meshgrid((2 * np.arange(H * 10) + .5) / 20, (2 * np.arange(W * 10) + .5) / 20, indexing='ij')
    Pt, ok = dense(F, v, u, w, [o / FUM for o in OFFS]); lim = np.array([26493, 26493, 15137]); pad = 80
    ok &= ((Pt >= pad) & (Pt <= lim - 1 - pad)).all((0, -1))              # every layer inside the band with room for a window
    rr = np.nonzero(ok.any(1))[0]; cc = np.nonzero(ok.any(0))[0]; r0, r1, c0, c1 = int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1
    save_job(job, Pt[:, r0:r1, c0:c1], ok[r0:r1, c0:c1], dict(scroll='PHerc1203', surface=name, px_um=2 * 9.362, box=[r0, r1, c0, c1], z_share_in_band=share, cm2=float(ok.sum() * (2 * 9.362e-4) ** 2)))

def points(job):
    """zyx points (L,h,w,3) float32 and validity"""
    import tifffile
    m = json.load(open(job + '/meta.json')); A = np.stack([tifffile.imread(f'{job}/surf/{c}.tif') for c in 'zyx'], -1).reshape(m['L'], m['h'], m['w'], 3); return A, np.load(job + '/ok.npy'), m

def need_chunks(Pzyx, step=64, side=128, chunk=128):
    """chunks touched by the windows that stos.infer_surface makes for these points (step = side // 2)"""
    c = np.unique(np.floor(Pzyx / step).astype(np.int64), axis=0); out = set()
    for d in np.ndindex(2, 2, 2):
        w = c - np.array(d)
        for e in np.ndindex(2, 2, 2):
            out.update(map(tuple, np.unique((w * step + np.array(e) * (side - 1)) // chunk, axis=0)))
    return sorted(t for t in out if min(t) >= 0)

def fetch(job, vol):
    from concurrent.futures import ThreadPoolExecutor
    P, ok, m = points(job); key = VOLS[m['scroll']]; d = f'{vol}/{m["scroll"]}/0'; os.makedirs(d, exist_ok=True); z = get(key + '/0/.zarray'); open(d + '/.zarray', 'wb').write(z); sh = json.loads(z)['shape']
    C = [c for c in need_chunks(P[:, ok].reshape(-1, 3)) if all(c[k] * 128 < sh[k] for k in range(3))]; log(job, 'chunks needed', len(C), '= %.1f GB at most' % (len(C) * 2.097e-3))
    def one(c):
        f = f'{d}/{c[0]}/{c[1]}/{c[2]}'
        if os.path.exists(f) or os.path.exists(f + '.none'): return 0
        os.makedirs(os.path.dirname(f), exist_ok=True); b = get(f'{key}/0/{c[0]}/{c[1]}/{c[2]}', missing_ok=True)
        if b is None: open(f + '.none', 'w').close(); return 0
        assert len(b) == 128 ** 3; open(f + '.part', 'wb').write(b); os.rename(f + '.part', f); return 1
    n = 0
    with ThreadPoolExecutor(96) as ex:
        for i, r in enumerate(ex.map(one, C)):
            n += r
            if i % 2000 == 0: log(job, 'fetched', i, 'of', len(C), 'new', n)
    log(job, 'FETCH DONE new', n); open(job + '/FETCHED', 'w').write(str(len(C)))

def shim(code):
    """villa's stos code without the heavy package __init__; vc_reader is replaced by the two small things stos.infer needs here"""
    sys.path.insert(0, code + '/shim')
    import types, tifffile
    vr = types.ModuleType('vc_reader'); rd = types.ModuleType('vc_reader.reader'); tx = types.ModuleType('vc_reader.tifxyz')
    def no(*a, **k): raise RuntimeError('vc_reader is not installed: local plain zarr only')
    rd.load_basic_auth = rd.open_node = no
    class Surf: pass
    def read(d, mask=True, **k):
        s = Surf(); s.xyz = np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1).astype(np.float32); s.valid = np.isfinite(s.xyz).all(-1) & (s.xyz[..., 2] > 0); return s
    tx.read = read; vr.reader = rd; vr.tifxyz = tx; sys.modules.update({'vc_reader': vr, 'vc_reader.reader': rd, 'vc_reader.tifxyz': tx})

def onsheet(job, vol, code):
    """rule 4. Blocks of 1 mm; a block counts when at least half of it is valid. Decided from CT brightness only."""
    shim(code); from vesuvius.ink_detection.stos.data import try_open_raw_zarr
    P, ok, m = points(job); V = try_open_raw_zarr(f'{vol}/{m["scroll"]}', 0); assert V is not None; s = 2; okk = ok[::s, ::s]; B = {}
    for li, o in enumerate(m['offs']):
        q = np.rint(P[li, ::s, ::s][okk]).astype(np.int64); a = np.zeros(okk.shape, np.float32); a[okk] = V.read_voxels(q[:, 0], q[:, 1], q[:, 2]); B[o] = a
    b = max(1, int(round(1000 / (m['px_um'] * s)))); h, w = okk.shape[0] // b, okk.shape[1] // b; blk = lambda a: a[:h * b, :w * b].reshape(h, b, w, b).sum((1, 3))
    n = blk(okk.astype(np.float32)); g = n >= .5 * b * b; on = blk(B[0]) / np.maximum(n, 1); off = (blk(B[120]) + blk(B[-120])) / 2 / np.maximum(n, 1)
    r = dict(blocks=int(g.sum()), share_on_brighter=float((on > off)[g].mean()), mean_by_offset={str(o): float(B[o][okk].mean()) for o in m['offs']}, share_zero_on={str(o): float((B[o][okk] == 0).mean()) for o in m['offs']})
    r['pass'] = bool(r['share_on_brighter'] >= .6); json.dump(r, open(job + '/onsheet.json', 'w'), indent=1); log(job, 'ONSHEET', r)

def stos(job, vol, code, ckpt):
    """python -m vesuvius.ink_detection.stos.infer --checkpoint CKPT --volume VOL --tifxyz SURF --out OUT.npz   (all defaults)"""
    shim(code); import torch
    from vesuvius.ink_detection.stos import model as SM, infer
    ld = torch.load
    def safe(path, map_location=None, weights_only=False, **k): return ld(path, map_location=map_location, weights_only=True)   # untrusted file: tensors and plain values only
    SM.torch.load = safe if os.environ.get('PEEK_UNSAFE') != '1' else ld
    m = json.load(open(job + '/meta.json')); log(job, 'stos starts, cuda', torch.cuda.is_available())
    rd = infer._read_aligned_windows; cnt = [0, 0]
    def counted(volume, origins, side, device):                          # progress only; the call itself is unchanged
        cnt[0] += len(origins)
        if cnt[0] >= cnt[1]: log(job, 'windows read', cnt[0]); cnt[1] += 4000
        return rd(volume, origins, side, device)
    infer._read_aligned_windows = counted
    infer.main(['--checkpoint', ckpt, '--volume', f'{vol}/{m["scroll"]}', '--tifxyz', job + '/surf', '--out', job + '/prob.npz'])
    p = np.load(job + '/prob.npz')['prob_HW'].reshape(m['L'], m['h'], m['w']); log(job, 'STOS DONE', p.shape, 'seen share', float(np.isfinite(p).mean()), 'mean on-sheet', float(np.nanmean(p[0])))
    open(job + '/STOS_DONE', 'w').write('ok')

if __name__ == '__main__':
    a = sys.argv[1:]; code = os.path.dirname(os.path.abspath(__file__))
    if a[0] == 'prep841': prep841(a[1])
    elif a[0] == 'prep1203': prep1203(a[1], a[2])
    elif a[0] == 'prepseg': prepseg(a[1], a[2], a[3])
    elif a[0] == 'fetch': fetch(a[1], a[2])
    elif a[0] == 'onsheet': onsheet(a[1], a[2], code)
    elif a[0] == 'stos': stos(a[1], a[2], code, a[3])
