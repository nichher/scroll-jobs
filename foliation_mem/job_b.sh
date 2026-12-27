. foliation_mem/common.sh; get_source; ours; export P SRC; H=$GITHUB_WORKSPACE/foliation_mem
cd $ROOT; mkdir -p res; for f in in/*.zst; do zstd -dc $f | tar x; rm $f; done; ls work/patches*.npz | wc -l
cp -r $SRC/tests $SRC/bench $SRC/dev $SRC/README.md $SRC/pyproject.toml ours/ 2>/dev/null
export PYTHONPATH=$ROOT/ours
(cd ours && python -c 'import foliation; print(foliation.__file__)' && python -m pytest -q --deselect tests/test_install.py::test_installed_command 2>&1 | tail -6) | tee res/tests_ours.log
export PROBE=$ROOT/res/probe_ours.jsonl
python $H/test_lean.py
python $H/run_probe.py $P --origin 3072 2048 1280 --size 4864 2816 3712 --umbilicus $SRC/bench/PHerc0139_axis_9um.json --work work --out turns > res/run_ours.log 2>&1 & p=$!
python $H/watch.py $p res/watch_ours.csv &
wait $p; tail -3 res/run_ours.log; grep -E 'solve|direction|groups|relations$|cuts' res/run_ours.log | tail -30
sort -t, -k3n res/watch_ours.csv | tail -1; sort -t, -k2n res/watch_ours.csv | tail -1
python $H/digest.py work turns > res/digest_ours.txt; wc -l res/digest_ours.txt
grep -E '"depth": [01],' res/probe_ours.jsonl | cut -c1-200 | tail -80
