"""Where the written turns cross one plane of the scan, and the scan there: python plane.py TURNS Z OUT.npz

OUT holds: seg (n, 4) the pieces of line x1 y1 x2 y2 in voxels of the full scan, turn and rank (0 = largest piece of its
turn) of each, ct4 the plane at a quarter of the resolution, band the rows around the axis at full resolution with its
first row band_y0, axis (y, x) of the scroll in this plane, z."""
import glob, json, os, sys
import numpy as np
from foliation.io import Volume, load_umbilicus, read_tifxyz


def cross(g, z0):
    """Segments where a tifxyz grid (rows, cols, zyx; -1 = missing) crosses the plane z = z0, as (n, 4) x1 y1 x2 y2."""
    ok = g[..., 0] >= 0
    d = np.where(ok, g[..., 0] - z0, np.nan).astype(np.float64)
    xy = g[..., :0:-1].astype(np.float64)  # (rows, cols, 2) as x, y

    def edge(a, b, pa, pb):
        hit = np.isfinite(a) & np.isfinite(b) & ((a < 0) != (b < 0))
        with np.errstate(invalid='ignore', divide='ignore'):
            t = np.where(hit, a / (a - b), 0.0)
        return hit, pa + t[..., None] * (pb - pa)

    hh, hp = edge(d[:, :-1], d[:, 1:], xy[:, :-1], xy[:, 1:])  # along a row: (r, c) to (r, c + 1)
    vh, vp = edge(d[:-1], d[1:], xy[:-1], xy[1:])  # down a column: (r, c) to (r + 1, c)
    full = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    e = [(hh[:-1], hp[:-1]), (hh[1:], hp[1:]), (vh[:, :-1], vp[:, :-1]), (vh[:, 1:], vp[:, 1:])]  # top, bottom, left, right of a cell
    two = full & (sum(h.astype(np.int8) for h, _ in e) == 2)
    out = []
    for i in range(4):
        for j in range(i + 1, 4):
            m = two & e[i][0] & e[j][0]
            out.append(np.concatenate([e[i][1][m], e[j][1][m]], 1))
    return np.concatenate(out).astype(np.float32)


if __name__ == '__main__':
    src, z0, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seg, turn, rank = [], [], []
    for d in sorted(glob.glob(os.path.join(src, 'w*_*'))):
        g, meta = read_tifxyz(d)
        ok = g[..., 0] >= 0
        if not ok.any() or g[..., 0][ok].min() > z0 or g[..., 0][ok].max() < z0:
            continue
        s = cross(g, z0 + 0.5)  # the middle of the slice
        if len(s):
            seg.append(s)
            turn.append(np.full(len(s), int(meta.get('turn', os.path.basename(d)[1:].split('_')[0])), np.int16))
            rank.append(np.full(len(s), int(os.path.basename(d).split('_')[1]), np.int16))
    seg, turn, rank = np.concatenate(seg), np.concatenate(turn), np.concatenate(rank)
    v = json.load(open(os.environ['SRC'] + '/bench/windows.json'))['volumes']['PHerc0139']
    url = f'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/{v["id"]}-{v["scan"]}-masked.zarr'
    a4, a0 = Volume(url, '2'), Volume(url, '0')
    ct4 = a4.read((z0 // 4, 0, 0), (z0 // 4 + 1, *a4.shape[1:]))[0]
    ax = load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json')(float(z0))[1:]
    y0 = max(int(ax[0]) - 320, 0)
    band = a0.read((z0, y0, 0), (z0 + 1, min(y0 + 640, a0.shape[1]), a0.shape[2]))[0]
    np.savez_compressed(out, seg=seg, turn=turn, rank=rank, ct4=ct4, band=band, band_y0=y0, axis=np.array(ax, float), z=z0, shape=np.array(a0.shape))
    u = np.unique(turn)
    print(json.dumps(dict(z=z0, segments=len(seg), turn_numbers=len(u), lowest=int(u.min()), highest=int(u.max()), largest_pieces_share=round(float((rank == 0).mean()), 3), ct4=list(ct4.shape), ct4_dtype=str(ct4.dtype), band=list(band.shape), axis_yx=[round(float(x), 1) for x in ax])))
