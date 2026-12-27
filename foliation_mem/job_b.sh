. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem
cd $ROOT; mkdir -p res; for f in in/*.zst; do zstd -dc $f | tar x; rm $f; done; ls work/patches*.npz | wc -l
python - <<'PY'
import glob, numpy as np
print('patches', sum(len(np.load(f)['key']) for f in glob.glob('work/patches*.npz')))
z = np.load('work/patches009.npz'); print({n: (str(z[n].dtype), z[n].shape) for n in z.files})
PY
export PYTHONPATH=$ROOT/ours
for f in tests/test_solve.py tests/test_scroll.py tests/test_geometry.py tests/test_margin.py; do (cd $SRC && python -c 'import foliation; print(foliation.__file__)' && python -m pytest -q $f 2>&1 | tail -15); done
mkdir -p a b; for d in a b; do ln -sf $ROOT/work/patches*.npz $d/; done
echo == base; PYTHONPATH=$SRC PROBE=$ROOT/res/rel_base.jsonl python $H/relate_one.py a 9 0
echo == ours; PROBE=$ROOT/res/rel_ours.jsonl python $H/relate_one.py b 9 0
echo == ours, warm; python $H/relate_one.py b 9
rm -f a/patches* b/patches*; python $H/digest.py a > a.txt; python $H/digest.py b > b.txt; wc -l a.txt; diff a.txt b.txt && echo SAME RELATIONS
grep -v '"depth": 0' res/rel_base.jsonl | cut -c1-900; cut -c1-300 res/rel_ours.jsonl
