"""Memory and time of writing one turn: python turn_test.py WORK MODE TURN ... (each in its own process)"""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

def one(work, mode, n):
    import probe
    from foliation import io, mesh
    from foliation.scroll import Scroll
    me = json.load(open(work + '/region.json'))
    s = Scroll(me['path'], me['origin'], me['shape'], io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), work, hand=-1, log=None)
    def peak():
        h = probe.status()[1]; open('/proc/self/clear_refs', 'w').write('5'); return round(h)
    if mode == 'mmd':
        mesh.LU = dict(permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    splu, out = mesh.splu, dict(turn=n, mode=mode)
    def lu(A, **k):
        t = time.time(); r = splu(A, **k); out['nnz_M'] = round((r.L.nnz + r.U.nnz) / 1e6) if os.environ.get('NNZ') else 0; out['lu_s'] = round(time.time() - t, 1); return r
    mesh.splu = lu
    out['start'] = peak(); t = time.time()
    m = s.wrap(n); out['wrap_s'] = round(time.time() - t, 1); out['wrap'] = peak()
    if m is None or not len(m[0]): print(json.dumps(out)); return
    V, T, ok, piece = m
    v = np.nonzero(piece == 0)[0]; new = np.full(len(V), -1); new[v] = np.arange(len(v))
    X, T = V[v], new[T[piece[T[:, 0]] == 0]]
    out.update(n=len(X), m=len(T)); t = time.time()
    U, F, sg, W = mesh.flatten(X, T); out['flat_s'] = round(time.time() - t, 1); out['flatten'] = peak()
    g, c = mesh.to_grid(U, F, X, ok[v], 20.0); out['grid'] = peak()
    np.save(f'/tmp/g_{mode}_{n}.npy', g); print(json.dumps(out), flush=True)

if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[4] == 'x':
        one(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        for n in sys.argv[3:]:
            subprocess.run([sys.executable, __file__, sys.argv[1], sys.argv[2], n, 'x'], check=True)
