set -eo pipefail
. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem
cd $ROOT; mkdir -p res; for f in in/*.zst; do zstd -dc $f | tar x; rm $f; done
cp -r $SRC/tests $SRC/bench $SRC/dev $SRC/README.md $SRC/pyproject.toml ours/
export PYTHONPATH=$ROOT/ours
python $H/look.py; mkdir -p res; mv look res/
python $H/test_lean.py; python $H/test_warm.py $ROOT/ours/foliation; find $ROOT/ours -name __pycache__ -prune -exec rm -r {} +
(cd ours && python -m pytest -q --deselect tests/test_install.py::test_installed_command 2>&1 | tail -6) | tee res/tests_ours.log
gh run download 52541186260 -R nichher/scroll-jobs -n fm-A-res -D base
export PROBE=$ROOT/res/probe_ours.jsonl
python $H/run_probe.py $P --origin 3072 2048 1280 --size 4864 2816 3712 --umbilicus $SRC/bench/PHerc0139_axis_9um.json --work work --out turns --memory 5 > res/run_ours.log 2>&1 & p=$!
python $H/watch.py $p res/watch_ours.csv & (while kill -0 $p 2>/dev/null; do sleep 600; tail -1 res/run_ours.log; tail -1 res/watch_ours.csv; done) &
wait $p && rc=0 || rc=$?; tail -4 res/run_ours.log; [ $rc = 0 ]
grep -E 'solve|direction|groups|cuts' res/run_ours.log
sort -t, -k3n res/watch_ours.csv | tail -1; sort -t, -k2n res/watch_ours.csv | tail -1
python $H/digest.py work turns > res/digest_ours.txt; wc -l res/digest_ours.txt
diff base/digest_base.txt res/digest_ours.txt > res/diff.txt && (echo EVERYTHING IDENTICAL | tee res/verdict.txt) || (echo DIFFERENT $(grep -c '^<' res/diff.txt); head -5 res/diff.txt)
echo == extraction, both versions on this machine
for k in 0 12; do
  PYTHONPATH=$SRC python $H/extract.py xa 3072 2048 1280 4864 2816 3712 $k; python $H/extract.py xb 3072 2048 1280 4864 2816 3712 $k
done
python $H/digest.py xa > res/xa.txt; python $H/digest.py xb > res/xb.txt; wc -l res/xa.txt; diff res/xa.txt res/xb.txt && (echo EXTRACTION IDENTICAL | tee -a res/verdict.txt)
