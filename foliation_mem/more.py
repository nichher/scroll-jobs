"""More evidence about stacking links: the gap against the local spacing of wraps, and closed loops through other links."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def pitch(mid, sd, near=64, cell=16.0, seed=0):
    """Local median gap at each link: median of the `near` closest links (of a sample), looked up once per cell."""
    if not len(sd):
        return np.ones(0)
    pick = np.random.default_rng(seed).permutation(len(sd))[:300000]
    tree = cKDTree(mid[pick])
    q = np.floor(mid / cell).astype(np.int64)
    u, to = np.unique(q, axis=0, return_inverse=True)
    near = min(near, len(pick))
    out = np.zeros(len(u))
    for a in range(0, len(u), 100000):
        i = tree.query((u[a:a + 100000] + 0.5) * cell, k=near, workers=-1)[1].reshape(-1, near)
        out[a:a + 100000] = np.median(sd[pick][i], axis=1)
    return np.maximum(out[to.ravel()], 1e-3)


class Loops:
    """Paths from i to j that avoid the link itself: how many, and the mean step they give less the step of the link.
    A: contact matrices by step (Clf.rows), I, J, want: all stacking links."""
    def __init__(s, A, n, I, J, want, ok):
        s.B = (A[-1] + A[0] + A[1]).tocsr()
        s.Bv = (A[1] - A[-1]).tocsr()
        i, j, w = I[ok], J[ok], want[ok].astype(np.float32)
        ii, jj = np.r_[i, j], np.r_[j, i]
        s.S = sparse.csr_matrix((np.ones(len(ii), np.float32), (ii, jj)), (n, n))
        s.Sv = sparse.csr_matrix((np.r_[w, -w], (ii, jj)), (n, n))

    def features(s, I, J, want):
        dot = lambda P, Q: np.asarray(P.multiply(Q).sum(1)).ravel()
        out = []
        for a in range(0, len(I), 100000):
            i, j, w = I[a:a + 100000], J[a:a + 100000], want[a:a + 100000]
            Bi, Bvi, Bj, Bvj, Si, Svi, Sj, Svj = s.B[i], s.Bv[i], s.B[j], s.Bv[j], s.S[i], s.Sv[i], s.S[j], s.Sv[j]
            cols = []
            BS, BSv = Bi @ s.S, Bvi @ s.S + Bi @ s.Sv
            for n, t in ((dot(Si, Bj) + dot(Bi, Sj), dot(Svi, Bj) - dot(Si, Bvj) + dot(Bvi, Sj) - dot(Bi, Svj)),  # one stacking, one contact
                         (dot(Bi, Bj), dot(Bvi, Bj) - dot(Bi, Bvj)),  # two contacts
                         (dot(Si, Sj), dot(Svi, Sj) - dot(Si, Svj)),  # two stackings: something lies between or beside
                         (dot(BS, Bj), dot(BSv, Bj) - dot(BS, Bvj))):  # contact, stacking, contact
                cols += [n, np.where(n > 0, t / np.maximum(n, 1) - w, np.nan)]
            out.append(np.column_stack(cols))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 8), np.float32)
