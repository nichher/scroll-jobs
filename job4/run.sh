#!/bin/bash
# a whole scroll on one rented machine with many cores (interruptible): foliation_mem/laptop_scroll.sh, picked up again after every pause
export DEBIAN_FRONTEND=noninteractive HOME=/root; J=/root/job; mkdir -p $J/out
grep -q avx2 /proc/cpuinfo || { echo "$(date -u +%m-%dT%H:%M:%SZ) cpu: FAILED: this processor has no AVX2 ($(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2)); the solver would stop with Illegal instruction" | tee -a $J/out/status.txt; exit 9; }
date -u; for t in 1 2 3 4 5; do [ -f /root/SETUP ] && break; { apt-get update -qq && apt-get install -y -qq python3-pip python3-venv git zstd curl > /dev/null && touch /root/SETUP; } || { echo "setup try $t failed"; sleep 20; }; done
c=$(cat $J/CORES 2>/dev/null || nproc); m=$(cat $J/RAMGB 2>/dev/null || free -g | awk '/Mem/{print $2}'); w=$(( m / 4 )); [ $w -gt $c ] && w=$c; [ $w -gt 40 ] && w=40; [ $w -lt 4 ] && w=4
export WORKERS=$w LOGCOPY=$J/out/status.txt TURNS_GB=$(( m / 3 > 40 ? 40 : m / 3 )); echo "cores $c ram $m workers $w"; df -h /root | tail -1
set -- $(cat $J/ARGS); N=$1
bash $J/foliation_mem/laptop_scroll.sh "$@"; rc=$?; echo "scroll ended $rc"; date -u
W=/root/scroll_$N; cp $W/*.log $J/out/ 2>/dev/null
if [ $rc = 0 ] && [ ! -f $J/out/ALLDONE ]; then
  . $W/venv/bin/activate; python $J/foliation_mem/pack.py $W/fm/turns $J/out/turns 95 > $J/out/pack.log 2>&1; cp $W/fm/turns/turns.json $J/out/ 2>/dev/null
  (cd $W/fm && tar c work/layers*.npz work/region.json 2>/dev/null | zstd -T0 -3 > $J/out/layers.tar.zst.part && mv $J/out/layers.tar.zst.part $J/out/layers.tar.zst)
  du -sh $J/out; touch $J/out/ALLDONE
fi
# stay up to be collected (the guard ends the machine at LIM hours at the latest); FETCHED ends the wait
for i in $(seq 480); do [ -f $J/FETCHED ] && break; sleep 60; done
