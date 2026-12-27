# only the solve of the 19 slabs, from the original's patches and relations: same layers?
set -eo pipefail
. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem
cd $ROOT; mkdir -p res; for f in in/*.zst; do zstd -dc $f | tar x; rm $f; done
gh run download 52143102357 -R nichher/scroll-jobs -n fm-A-rel -D rel; zstd -dc rel/rel.tar.zst | tar x; rm -r rel work/layers*.npz
gh run download 52143102357 -R nichher/scroll-jobs -n fm-A-res -D base
export PYTHONPATH=$ROOT/ours; python $H/test_lean.py; python $H/test_warm.py $ROOT/ours/foliation
export PROBE=$ROOT/res/probe_solve.jsonl
cat > run_solve.py <<'PY'
import os, sys
sys.path.insert(0, os.environ['GITHUB_WORKSPACE'] + '/foliation_mem')
import probe; probe.install()
from foliation import io
from foliation.scroll import Scroll
Scroll(os.environ['P'], (3072, 2048, 1280), (4864, 2816, 3712), io.load_umbilicus(os.environ['SRC'] + '/bench/PHerc0139_axis_9um.json'), 'work', hand=-1).solve()
PY
for T in 330 200 150; do timeout $T python run_solve.py || echo "interrupted after $T s: $(ls work/state* 2>/dev/null | tr '\n' ' ')"; [ -e work/layers018.npz ] && break; done   # interrupted on purpose
[ -e work/layers018.npz ] || python run_solve.py
grep -E '"depth": [012],' res/probe_solve.jsonl | cut -c1-160 | tail -12
rm work/patches*.npz work/relations*.npz; python $H/digest.py work > res/layers.txt; grep '^layers' base/digest_base.txt > base/layers.txt; wc -l res/layers.txt
diff base/layers.txt res/layers.txt && echo LAYERS IDENTICAL AFTER INTERRUPTIONS | tee res/verdict.txt
