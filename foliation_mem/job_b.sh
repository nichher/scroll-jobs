. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem
cd $ROOT; mkdir -p res surf; for f in in/*.zst; do zstd -dc $f | tar x; rm $f; done
export PYTHONPATH=$ROOT/ours
python - <<'PY'
import os, sys
if __name__ == '__main__':
    from foliation import io
    from foliation.scroll import Scroll
    s = Scroll(os.environ['P'], (3072, 2048, 1280), (4864, 2816, 3712), io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), 'work', hand=-1, tidy=True)
    s.run()
PY
du -sh work; ls -la work | head -30; df -h / | tail -1
tar c work/surface*.npz work/layers*.npz work/region.json | zstd -T0 -3 > surf/surf.tar.zst; ls -la surf
for t in 30 70 100 115; do for m in new mmd; do python $H/turn_test.py work $m $t; done; PYTHONPATH=$SRC python $H/turn_test.py work old $t; done | tee res/turns.jsonl
python - <<'PY'
import numpy as np
for n in (30, 70, 100, 115):
    a, b, c = (np.load(f'/tmp/g_{m}_{n}.npy') for m in ('old', 'new', 'mmd'))
    print(n, 'new same bytes', a.tobytes() == b.tobytes(), 'mmd shape', a.shape, c.shape, 'largest difference (voxels)', float(np.abs(a - c)[(a[..., 0] >= 0) & (c[..., 0] >= 0)].max()) if a.shape == c.shape else None, 'mask differs', int(((a[..., 0] >= 0) != (c[..., 0] >= 0)).sum()) if a.shape == c.shape else None)
PY
