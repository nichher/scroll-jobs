"""Picture of one plane of the scan with the written turns: python figure_plane.py PLANE.npz TURNS.json OUT.png

PLANE.npz is written by plane.py and TURNS.json by the turns stage; both are in the branch pherc0139-turns.
Left: the whole plane, every piece of line coloured by its turn number, pieces that do not lie flat in one other colour.
Right: a detail at the full resolution of the scan, even and odd turn numbers in two colours.
Also prints the check along rays from the axis: how the turn number changes from one written sheet to the next."""
import json, sys
import numpy as np

VOX = 9.362e-3  # mm per voxel of scan 20250728140407
FLAT = 1.5  # a piece lies flat if 95 % of its area is stretched by less than this (stretch95 of SpiraFolia)


def load(npz, turns_json):
    d = np.load(npz)
    st = {p['name']: p['stretch95'] for p in json.load(open(turns_json))['pieces']}
    turn, rank = d['turn'].astype(int), d['rank'].astype(int)
    flat = np.array([st[f'w{t:03d}_{r}'] for t, r in zip(turn, rank)]) < FLAT
    return dict(S=d['seg'].reshape(-1, 2, 2), turn=turn, flat=flat, ct4=d['ct4'], band=d['band'], by0=int(d['band_y0']), axis=d['axis'], z=int(d['z']))


def ray_steps(S, turn, axis_yx, n=720, rmin=150.0):
    """Difference of the turn numbers of neighbouring sheets along n rays from the axis, beyond rmin voxels."""
    c = np.array([axis_yx[1], axis_yx[0]])
    p, q = S[:, 0] - c, S[:, 1] - c
    out = []
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        u = np.array([np.cos(th), np.sin(th)])
        v = np.array([-u[1], u[0]])
        a, b = p @ v, q @ v
        hit = (a < 0) != (b < 0)
        t = a[hit] / (a[hit] - b[hit])
        r = (p[hit] + t[:, None] * (q[hit] - p[hit])) @ u
        ok = r > rmin
        out.append(np.diff(turn[hit][ok][np.argsort(r[ok])]))
    return np.concatenate(out)


def draw(D):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, Rectangle

    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'legend.frameon': False, 'xtick.direction': 'out',
        'savefig.bbox': 'tight', 'savefig.dpi': 260,
    })
    S, turn, flat, ct4, band, by0, axis = (D[k] for k in ('S', 'turn', 'flat', 'ct4', 'band', 'by0', 'axis'))
    top = float(np.percentile(ct4[ct4 > 0], 99.5))

    def grey(v):  # the scan drawn light: air white, papyrus grey
        return 1 - 0.5 * np.clip(v.astype(float) / top, 0, 1)

    ln = np.hypot(S[:, 1, 0] - S[:, 0, 0], S[:, 1, 1] - S[:, 0, 1])
    mid = S.mean(1)
    x0, x1, y0, y1 = axis[1] + 900, axis[1] + 1320, axis[0] - 210, axis[0] + 210
    fig = plt.figure(figsize=(7.2, 4.15))
    a, b = fig.add_axes([0.035, 0.115, 0.455, 0.79]), fig.add_axes([0.535, 0.115, 0.455, 0.79])
    w = ct4.shape[1] * 4
    a.imshow(grey(ct4), cmap='gray', vmin=0, vmax=1, extent=(0, w, ct4.shape[0] * 4, 0), interpolation='bilinear')
    lc = LineCollection(S[flat], array=turn[flat], cmap='viridis', linewidths=0.3)
    a.add_collection(lc)
    a.add_collection(LineCollection(S[~flat], colors='#EE3377', linewidths=0.55))
    a.set_aspect('equal')
    a.set_xlim(0, w)
    a.set_ylim(w, 0)
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', lw=0.8, zorder=5))
    for ya, yb in ((y0, 1), (y1, 0)):
        fig.add_artist(ConnectionPatch((x1, ya), (0, yb), 'data', 'axes fraction', axesA=a, axesB=b, color='k', lw=0.5))
    bar = 10 / VOX
    a.plot([6350 - bar, 6350], [6380, 6380], color='k', lw=1.6, solid_capstyle='butt')
    a.text(6350 - bar / 2, 6310, '10 mm', ha='center', va='bottom', fontsize=7)
    cand = np.where(~flat & (ln > 60))[0]
    if len(cand):
        k = cand[np.argmin(np.hypot(mid[cand, 0] - 1250, mid[cand, 1] - 1800))]
        a.annotate('pieces that do not lie flat', xy=tuple(mid[k]), xytext=(150, 380), fontsize=8, color='#B0144F', va='center', ha='left',
                   arrowprops=dict(arrowstyle='-', color='#B0144F', lw=0.5, shrinkA=1, shrinkB=0, relpos=(0.4, 0)))
    a.set_title('Whole plane: the numbers rise outwards')
    cb = fig.colorbar(lc, cax=fig.add_axes([0.13, 0.062, 0.26, 0.022]), orientation='horizontal')
    cb.set_ticks([50, 75, 100, 125, 150])
    cb.outline.set_linewidth(0.4)
    fig.text(0.12, 0.073, 'turn number', ha='right', va='center', fontsize=8)
    b.imshow(grey(band), cmap='gray', vmin=0, vmax=1, extent=(0, band.shape[1], by0 + band.shape[0], by0), interpolation='nearest')
    b.add_collection(LineCollection(S[flat & (turn % 2 == 0)], colors='#004488', linewidths=0.7))
    b.add_collection(LineCollection(S[flat & (turn % 2 == 1)], colors='#D55E00', linewidths=0.7))
    b.add_collection(LineCollection(S[~flat], colors='#EE3377', linewidths=1.2))
    b.set_aspect('equal')
    b.set_xlim(x0, x1)
    b.set_ylim(y1, y0)
    tk, tl = [], []
    for t in np.unique(turn[flat]):  # every fifth turn number, where its line leaves the lower edge
        m = flat & (turn == t) & (np.abs(mid[:, 1] - y1) < 14) & (mid[:, 0] > x0) & (mid[:, 0] < x1)
        if t % 5 == 0 and m.any():
            tk.append(float(mid[m, 0].mean()))
            tl.append(int(t))
    b.set_xticks(tk)
    b.set_xticklabels(tl)
    for lab, t in zip(b.get_xticklabels(), tl):
        lab.set_color('#004488' if t % 2 == 0 else '#B04A00')
    b.set_xlabel('turn number (every fifth)')
    b.set_yticks([])
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    b.set_title(f'Detail, {(x1 - x0) * VOX:.1f} mm')
    b.legend(handles=[Line2D([], [], color='#004488', lw=1.2, label='even number'), Line2D([], [], color='#D55E00', lw=1.2, label='odd number')],
             loc='lower right', bbox_to_anchor=(1.0, 1.005), ncol=2, handlelength=1.4, columnspacing=1.2, borderaxespad=0, borderpad=0.2)
    for ax, s in ((a, 'a'), (b, 'b')):
        ax.text(-0.05, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
    return fig


def numbers(D):
    S, turn, flat = D['S'], D['turn'], D['flat']
    ln = np.hypot(S[:, 1, 0] - S[:, 0, 0], S[:, 1, 1] - S[:, 0, 1])
    d = ray_steps(S[flat], turn[flat], D['axis'])
    return dict(
        plane=D['z'], turn_numbers=int(len(np.unique(turn))), lowest=int(turn.min()), highest=int(turn.max()),
        line_m=round(float(ln.sum() * VOX / 1000), 2), on_flat_pieces=round(float(ln[flat].sum() / ln.sum()), 3),
        steps=int(len(d)), rise=round(float(np.mean(d > 0)), 4), by_one=round(float(np.mean(d == 1)), 4), by_two=round(float(np.mean(d == 2)), 4),
        same=round(float(np.mean(d == 0)), 4), fall=round(float(np.mean(d < 0)), 4),
    )


if __name__ == '__main__':
    import matplotlib

    matplotlib.use('Agg')
    D = load(sys.argv[1], sys.argv[2])
    print(json.dumps(numbers(D)))
    draw(D).savefig(sys.argv[3])
