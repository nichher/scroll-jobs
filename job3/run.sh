#!/bin/bash
# whole-scroll solve of PHerc0139 from saved patches and relations, scored on the 19-slab points; CPU only; ends by the guard
export DEBIAN_FRONTEND=noninteractive GITHUB_WORKSPACE=/root/job; J=/root/job; mkdir -p $J/out /root/fm/in /root/fm/seam
setup() { set -e
 apt-get update -qq; apt-get install -y -qq python3-pip python3-venv git zstd curl > /dev/null
 [ -d /root/venv ] || python3 -m venv /root/venv; . /root/venv/bin/activate
 . $J/foliation_mem/common.sh; [ -d $SRC/.git ] || get_source; ours; touch /root/SETUP; }
date -u; for t in 1 2 3 4 5; do [ -f /root/SETUP ] && break; (setup) || { echo "setup try $t failed"; sleep 20; }; done
. /root/venv/bin/activate; . $J/foliation_mem/common.sh; export P SRC PYTHONPATH=$ROOT/ours; cd $ROOT; H=$J/foliation_mem
nproc; free -g | sed -n 2p; df -h /root | tail -1; date -u; echo SETUP_OK
( while true; do sleep 30; { date -u; tail -n 3 $J/out/ctx.log 2>/dev/null | cut -c1-200; free -g | sed -n 2p; uptime; ls in | wc -l; } > $J/out/now.txt 2>&1; done ) &
while [ ! -f $J/DATA_OK ]; do sleep 5; done; date -u; echo DATA_OK
for f in in/*.zst; do zstd -dc $f | tar x && rm $f; done; mv seam/*.npz work/; mkdir -p work/piece; du -sh work; ls work/patches* | wc -l; ls work/relations* | wc -l
python $SRC/bench/bench.py traces data
set -- $(cat $J/ARGS); lo=$1; hi=$2; shift 2
python -u $H/ctx.py work data $lo $hi "$*" > $J/out/ctx.log 2>&1; echo "ctx ended $?"; date -u
cp work/score.json $J/out/ 2>/dev/null; grep SCORE $J/out/ctx.log | cut -c1-600
tar c work/layers*.npz work/region.json | zstd -T0 -3 > $J/out/layers.tar.zst.part && mv $J/out/layers.tar.zst.part $J/out/layers.tar.zst; ls -la $J/out
