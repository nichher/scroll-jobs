cd /workspace; df -h /workspace | tail -1; grep -c . t_main.log; tail -4 t_main.log | cut -c1-300; grep -m5 -i "error\|No space\|FAILED" t_main.log | cut -c1-300; tail -2 t_ours.log | cut -c1-200
cat > /root/rerun.sh <<'R'
cd /workspace; rm -rf build/main build/port build/ours bench/0826 bench/0125 bench/1203
n=60; cmake --build build/mainT --parallel $n -- -k 0 > t_main2.log 2>&1; tail -3 t_main2.log > /root/job/out/tbuild_main.txt
export QT_QPA_PLATFORM=offscreen
for t in ours main; do (cd build/${t}T && ctest -j 8 --timeout 200 > /workspace/ct_$t.log 2>&1); grep -E "tests passed|tests failed|\((Failed|Not Run|Timeout|Subprocess aborted|SEGFAULT)" /workspace/ct_$t.log | sort -u > /root/job/out/ctest2_$t.txt; done
(cd build/oursT && ctest --rerun-failed --output-on-failure --timeout 200 2>&1 | tail -c 9000) > /root/job/out/ctest2_ours_why.txt
touch /root/job/out/RERUN_DONE
R
(setsid nohup bash /root/rerun.sh > /root/rerun.log 2>&1 < /dev/null &); echo started
