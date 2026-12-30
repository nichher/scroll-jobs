#!/bin/bash
# fibre test on PHerc0139 (RULES.md); every stage is skipped when its result exists
export DEBIAN_FRONTEND=noninteractive HOME=/root; J=/root/job; O=$J/out; mkdir -p $O $J/data; export F9DATA=$J/data/; cd $J; date -u
sha256sum -c FROZEN.sha256 > $O/frozen.txt 2>&1 || { echo "FROZEN MISMATCH"; exit 9; }
for t in 1 2 3 4; do [ -f /root/SETUP ] && break; { apt-get update -qq && apt-get install -y -qq python3-pip python3-venv > /dev/null && python3 -m venv /root/v && /root/v/bin/pip install -q numpy==2.2.6 scipy==1.15.3 opencv-python-headless==4.12.0.88 numba==0.61.2 numcodecs==0.15.1 tifffile==2025.5.10 imagecodecs && touch /root/SETUP; } || sleep 20; done
c=$(cat CORES 2>/dev/null || nproc); m=$(cat RAMGB 2>/dev/null || free -g | awk '/Mem/{print $2}'); n=$(( (m-15) )); [ $n -gt $c ] && n=$c; [ $n -gt 90 ] && n=90; P=/root/v/bin/python; echo "cores $c ram $m workers $n"
seq 23 40 | xargs -P 6 -n 1 $P code/f9.py prep; seq 47 59 | xargs -P 6 -n 1 $P code/f9.py prep; date -u
[ -f data/holes.json ] || $P code/f9.py find; cp data/holes.json $O/; date -u
for f in 0 1; do [ -f $O/dev$f.npz ] || $P code/f9.py run dev $f $O/dev$f $n 999; done; date -u
[ -f $O/choice.json ] || $P code/verdict9.py choose $O | tee $O/DEV.txt
fl=$($P -c "import json;print(json.load(open('$O/choice.json'))['flip'])")
[ -f $O/test.npz ] || $P code/f9.py run test $fl $O/test $n 80; date -u
$P code/verdict9.py test $O | tee $O/VERDICT.txt; echo ALLDONE; touch $O/ALLDONE; date -u
