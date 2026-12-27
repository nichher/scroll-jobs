. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem; rm -rf $ROOT/in
cd $ROOT; mkdir -p res; cp -r $SRC/tests $SRC/bench $SRC/dev $SRC/README.md $SRC/pyproject.toml ours/ 2>/dev/null
export PYTHONPATH=$ROOT/ours
python $H/test_lean.py; python $H/test_warm.py $ROOT/ours/foliation
(cd ours && python -m pytest -q --deselect tests/test_install.py::test_installed_command 2>&1 | tail -6) | tee res/tests_ours.log
export PROBE=$ROOT/res/probe_ours.jsonl
/usr/bin/time -v python $H/run_probe.py $P --origin 3072 2048 1280 --size 4864 2816 3712 --umbilicus $SRC/bench/PHerc0139_axis_9um.json --work work --out turns --memory 5 > res/run_ours.log 2>&1 & p=$!
python $H/watch.py $p res/watch_ours.csv & (while kill -0 $p 2>/dev/null; do sleep 600; tail -1 res/run_ours.log; tail -1 res/watch_ours.csv; done) &
wait $p; tail -25 res/run_ours.log | grep -E 'surfaces of|Maximum|Elapsed'; grep -E 'solve|direction|groups|cuts' res/run_ours.log | tail
sort -t, -k3n res/watch_ours.csv | tail -1; sort -t, -k2n res/watch_ours.csv | tail -1; du -sh work
python $H/digest.py work turns > res/digest_ours.txt; wc -l res/digest_ours.txt
gh run download 52143102357 -R nichher/scroll-jobs -n fm-A-res -D base; diff base/digest_base.txt res/digest_ours.txt > res/diff.txt && echo EVERYTHING IDENTICAL || (grep -c '^<' res/diff.txt; head -5 res/diff.txt)
