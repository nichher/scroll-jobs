"""Second witness: the public 9 um flat-render readers (argus-v3, reader-v3, product) on the same surfaces, rendered by us from the 9 um scan.
  witness.py JOB VOL9DIR LIFTDIR
Reader network and checkpoints as pinned in yupengtang/vesuvius-3d-ink (commit ed4f05e): vendored villa reader, weights from the authors' pages with fixed
SHA-256, loaded with weights_only=True. Input convention copied from that repository's lift (ink3d_lift.py, released options): 17 layers one voxel apart,
first layer on the far side from the scroll axis, image as seen from the axis, rows along the scroll axis, per-tile robust normalisation, mean with the 180 degree turn.
Tile 384, stride 192 as in the team's maps. Variants: on (the sheet), off+ / off- (surface moved 120 um), shuf (the 17 layers in a fixed random order).
Writes JOB/wit_u8.npy (12 maps on the grid of the stos map) and JOB/wit.json."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peek
from peek import log
VOL9 = {'PHerc0841': ('PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr', 9.366), 'PHerc1203': ('PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr', 9.362)}
TEAM841 = [[0.2564503688930449, 0.0006685990678818032, 9.603563807151355e-05, -79.3086543562128], [-0.0006163676945665671, 0.256465129515963, -0.00014845325225652795, -62.667265760125815],
           [0.00024803106210993797, 0.0001795269707098035, 0.25656445460252536, 12784.432032701896]]      # team's published fine -> coarse (x, y, z)
K, T, ST = 17, 384, 192
VAR = [('on', 0.0, False), ('off+', 120.0, False), ('off-', -120.0, False), ('shuf', 0.0, True)]

def surface9(job):
    """dense surface at one pixel per 9 um voxel, in coarse voxels (xyz), unit normals, validity; grid = 2 x the stos grid"""
    m = json.load(open(job + '/meta.json')); r0, r1, c0, c1 = m['box']; rr, cc = np.arange(2 * r0, 2 * r1), np.arange(2 * c0, 2 * c1)
    if m['scroll'] == 'PHerc0841':
        X, v = peek.mesh(peek.P841 + 'mesh/20260220213127-on-20260319124803-2.403um.tifxyz/'); A = np.array(TEAM841); X = np.where(v[..., None], X @ A[:, :3].T + A[:, 3], -1); u, w = np.meshgrid((4 * rr + 1.5) / 20, (4 * cc + 1.5) / 20, indexing='ij')
    else:
        X, v = peek.mesh(f'PHerc1203/segments/raw/{m["surface"]}/'); u, w = np.meshgrid(rr / 20, cc / 20, indexing='ij')
    N, mk = peek.node_normals(X, v); P, ok = peek.bilin(X, v, u, w); n, okn = peek.bilin(N, mk & (np.linalg.norm(N, axis=-1) > 0), u, w); l = np.linalg.norm(n, axis=-1); ok &= okn & (l > .5); n /= np.maximum(l, 1e-9)[..., None]
    ok &= np.repeat(np.repeat(np.load(job + '/ok.npy'), 2, 0), 2, 1)        # the same area as the stos map
    return P, n, ok, m

def umbilicus(scroll, lift):
    cp = json.load(open(f'{lift}/umbilicus/umb_{scroll}.json'))['control_points']; return np.array([[c['z'], c['y'], c['x']] for c in cp], float)

def orient(P, n, ok, umb):
    """normals away from the scroll axis; image as seen from the axis with rows along z. Returns P, n, ok in the new image layout and the layout record."""
    z = P[..., 2][ok]; ax = np.stack([np.interp(z, umb[:, 0], umb[:, 2]), np.interp(z, umb[:, 0], umb[:, 1])], -1); out = P[ok][:, :2] - ax; s = (n[ok][:, :2] * out).sum(-1)
    share = float((s > 0).mean()); sign = 1.0 if share >= .5 else -1.0; n = n * sign; rec = dict(normal_outward_share=max(share, 1 - share), flipped_normal=sign < 0)
    g = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:]; dr = (P[1:, :-1] - P[:-1, :-1])[g]; dc = (P[:-1, 1:] - P[:-1, :-1])[g]; hand = float((np.cross(dr, n[:-1, :-1][g]) * dc).sum(-1).mean())
    tr = float(np.abs(dc[:, 2]).mean()) > float(np.abs(dr[:, 2]).mean()); rec['transposed'] = bool(tr)       # rows must run along the scroll axis
    if tr: P, n, ok = P.transpose(1, 0, 2), n.transpose(1, 0, 2), ok.T; hand = -hand
    mir = hand < 0; rec['mirrored'] = bool(mir)                              # want columns = rows x outward normal (right, seen from the axis)
    if mir: P, n, ok = P[:, ::-1], n[:, ::-1], ok[:, ::-1]
    rec['dist_from_axis_vox'] = [float(v) for v in np.quantile(np.linalg.norm(out, axis=-1), [.05, .5, .95])]
    return np.ascontiguousarray(P), np.ascontiguousarray(n), np.ascontiguousarray(ok), rec

def undo(a, rec):
    if rec['mirrored']: a = a[..., ::-1]
    if rec['transposed']: a = a.swapaxes(-1, -2)
    return a

def fetch9(scroll, P, ok, vol):
    """dense uint8 block of the 9 um scan around the points (zyx) and its origin"""
    from concurrent.futures import ThreadPoolExecutor
    key = VOL9[scroll][0]; sh = json.loads(peek.get(key + '/0/.zarray')); assert sh['compressor'] is None and sh['chunks'] == [128] * 3 and sh['dimension_separator'] == '/', sh
    q = P[ok][:, ::-1]; pad = 24; lo = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0) // 128; hi = (np.minimum(np.ceil(q.max(0)).astype(int) + pad, np.array(sh['shape']) - 1)) // 128 + 1
    V = np.zeros(tuple((hi - lo) * 128), np.uint8); c = np.unique(np.concatenate([np.floor((q + d) / 128).astype(int) for d in pad * (np.array(list(np.ndindex(2, 2, 2))) * 2 - 1)]), axis=0)
    c = c[((c >= lo) & (c < hi)).all(1)]; d = f'{vol}/{scroll}_9um'; os.makedirs(d, exist_ok=True)
    def one(i):
        f = f'{d}/{i[0]}_{i[1]}_{i[2]}'
        if os.path.exists(f): b = open(f, 'rb').read()
        else:
            b = peek.get(f'{key}/0/{i[0]}/{i[1]}/{i[2]}', missing_ok=True) or b''; open(f + '.part', 'wb').write(b); os.rename(f + '.part', f)
        if b: o = (np.array(i) - lo) * 128; V[o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128] = np.frombuffer(b, np.uint8).reshape(128, 128, 128)
        return len(b)
    with ThreadPoolExecutor(64) as ex: n = sum(ex.map(one, map(tuple, c)))
    log(scroll, '9 um block', V.shape, 'chunks', len(c), 'GB read %.1f' % (n / 1e9)); return V, lo * 128

def robust_mad(x, valid):
    import torch
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        q = x[i][valid[i]]
        if q.numel() < 2000: continue
        q = q[:: max(1, q.numel() // 400000)]; lo, hi = torch.quantile(q, 0.01), torch.quantile(q, 0.99); q = q.clamp(lo, hi); med = q.median(); mad = 1.4826 * (q - med).abs().median()
        out[i] = torch.where(valid[i], (x[i].clamp(lo, hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x[i]))
    return out

def readers(lift, dev):
    import torch
    sys.path.insert(0, lift)
    from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state, select_inference_weights
    from vesuvius.ink_detection.models.model import make_model
    nets = {}
    for name in ('argus-v3', 'reader-v3'):
        ck = torch.load(f'{lift}/weights/{name}.pth', map_location='cpu', weights_only=True); _, st = select_inference_weights(ck); net = make_model(config_from_checkpoint(ck)); load_model_state(net, st); nets[name] = net.to(dev).eval()
    return nets

def main(job, vol, lift):
    import torch, torch.nn.functional as F
    dev = torch.device('cuda'); P, n, ok, m = surface9(job); umb = umbilicus(m['scroll'], lift); shape0 = ok.shape; P, n, ok, rec = orient(P, n, ok, umb); log(job, 'layout', rec, 'grid', ok.shape, 'valid', float(ok.mean()))
    V, org = fetch9(m['scroll'], P, ok, vol); um = VOL9[m['scroll']][1]; nets = readers(lift, dev); H, W = ok.shape; perm = np.random.default_rng(17).permutation(K); log('layer order of shuf', perm.tolist())
    ks = -(np.arange(K) - K // 2).astype(np.float32)                          # first layer on the far (outward) side, as flip_w=True of the released lift
    acc = {(r, v[0]): np.zeros((H, W), np.float32) for r in nets for v in VAR}; wsum = np.zeros((H, W), np.float32); win = np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32) + 1e-3
    ys = sorted(set(list(range(0, max(H - T, 0) + 1, ST)) + [max(H - T, 0)])); xs = sorted(set(list(range(0, max(W - T, 0) + 1, ST)) + [max(W - T, 0)])); nt = 0; t0 = time.time()
    Pz = torch.from_numpy(P[..., ::-1].copy()).float(); Nz = torch.from_numpy(n[..., ::-1].copy()).float(); okt = torch.from_numpy(ok)
    for y in ys:
        for x in xs:
            sl = np.s_[y:y + T, x:x + T]; o = okt[sl]
            if o.float().mean() < .02: continue
            h, w = o.shape; p = torch.zeros(T, T, 3); p[:h, :w] = Pz[sl]; nn_ = torch.zeros(T, T, 3); nn_[:h, :w] = Nz[sl]; oo = torch.zeros(T, T, dtype=torch.bool); oo[:h, :w] = o
            pv = p[oo]; lo = (pv.min(0)[0].floor().long() - 24 - torch.from_numpy(org)).clamp(min=0); hi = torch.minimum(pv.max(0)[0].ceil().long() + 25 - torch.from_numpy(org), torch.tensor(V.shape))
            blk = torch.from_numpy(V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).to(dev).float()[None, None]; size = torch.tensor(blk.shape[2:], dtype=torch.float32, device=dev); p, nn_, oo = p.to(dev), nn_.to(dev), oo.to(dev)
            for vi, (vn, off_um, sh) in enumerate(VAR):
                q = p[None] + (torch.from_numpy(ks).to(dev)[:, None, None, None] + off_um / um) * nn_[None] - (torch.from_numpy(org).to(dev) + lo.to(dev)).float()      # (K,T,T,3) zyx index in the block
                g = (2 * q / (size - 1) - 1).flip(-1)[None]                   # align_corners=True: index i -> -1 + 2 i / (n - 1)
                lay = F.grid_sample(blk, g, mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0]      # (K,T,T)
                if sh: lay = lay[torch.from_numpy(perm).to(dev)]
                valid = oo[None] & (lay > 0); inp = robust_mad(lay[None], valid[None])[:, None]
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for rn, net in nets.items():
                        pr = 0
                        for f in ((), (3, 4)):
                            out = net(torch.flip(inp, f) if f else inp); out = out['ink'] if isinstance(out, dict) else out; out = out[0] if isinstance(out, (list, tuple)) else out
                            out = torch.sigmoid(out.float()).reshape(1, T, T); pr = pr + (torch.flip(out, [1, 2]) if f else out)
                        acc[(rn, vn)][sl] += (pr[0] / 2).cpu().numpy()[:h, :w] * win[:h, :w]
            wsum[sl] += win[:h, :w]; nt += 1
            if nt % 20 == 0: log(job, 'tiles', nt, 'of about', len(ys) * len(xs), '%.1f s per tile' % ((time.time() - t0) / nt))
    names = []; maps = []
    for vn, _, _ in VAR:
        a, r = [np.where(ok & (wsum > 0), acc[(k, vn)] / np.maximum(wsum, 1e-6), np.nan) for k in ('argus-v3', 'reader-v3')]
        for nm, mp in (('argus-v3', a), ('reader-v3', r), ('product', a * r)):
            mp = undo(mp, rec); assert mp.shape == shape0; h2, w2 = mp.shape[0] // 2, mp.shape[1] // 2; b = mp.reshape(h2, 2, w2, 2)
            with np.errstate(invalid='ignore'): c = np.isfinite(b).sum((1, 3)); mp2 = np.where(c >= 2, np.nansum(b, (1, 3)) / np.maximum(c, 1), np.nan)
            names.append(f'{nm}/{vn}'); maps.append(np.where(np.isfinite(mp2), 1 + np.rint(254 * np.clip(mp2, 0, 1)), 0).astype(np.uint8))
    np.save(job + '/wit_u8.npy', np.stack(maps)); json.dump(dict(names=names, layout=rec, tiles=nt, perm=perm.tolist()), open(job + '/wit.json', 'w'), indent=1); log(job, 'WITNESS DONE', names)

if __name__ == '__main__': main(*sys.argv[1:4])
