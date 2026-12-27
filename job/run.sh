#!/bin/bash
# resumes by itself: rounds, sheets and maps that exist are skipped
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1; J=/root/job; R=/workspace/peek; mkdir -p $R/dl $J/out/maps; cd $R
setup() { set -e
 apt-get update -qq; apt-get install -y -qq python3-pip git curl gcc libgl1 libglib2.0-0 libjemalloc2 libboost-program-options1.83.0 libopencv-core406t64 libopencv-imgproc406t64 libopencv-calib3d406t64 libceres4t64 libblosc1 libblosc2-2t64 libcurl4t64 libtiff6 libsqlite3-0 > /dev/null
 python3 -c 'import torch, torchvision' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages --ignore-installed torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
 python3 -c 'import cv2, blosc2, imagecodecs, einops' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages numpy scipy tifffile blosc2 pillow imagecodecs huggingface_hub safetensors opencv-python-headless einops tqdm pyyaml requests matplotlib
 [ -d dl/lift/.git ] || git clone -q --filter=blob:limit=300k https://github.com/yupengtang/vesuvius-3d-ink.git dl/lift
 (cd dl/lift && git checkout -q ed4f05e5336252f7810efc821ca03fab2d207175 && python3 fetch_reader.py && python3 fetch_reader.py --reader reader-v3)
 sha256sum dl/lift/weights/*.pth > $J/out/weights.sha; touch /workspace/SETUP; }
for t in $(seq 12); do [ -f /workspace/SETUP ] && break; (setup); [ -f /workspace/SETUP ] || { echo "setup try $t failed"; sleep 20; }; done
mkdir -p code out/maps /workspace/tools /workspace/easy2/S; cp $J/code/* code/; [ -d /workspace/tools/ours ] || tar xzf $J/in/tools-ours.tar.gz -C /workspace
[ -f code/libfollow.so ] || gcc -O3 -shared -fPIC -o code/libfollow.so code/follow.c
L=$(LD_LIBRARY_PATH=/workspace/tools/ours ldd /workspace/tools/ours/vc_grow_seg_from_seed | grep 'not found' | sort -u); echo "missing libs: ${L:-none}"; [ -z "$L" ] || { echo STOP; exit 1; }; nproc; nvidia-smi --query-gpu=name --format=csv,noheader; date -u
export W=/workspace/easy2 OPENBLAS_NUM_THREADS=1; B=$(cat $J/BAND); V=PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr; export UM=8.64; n=$(nproc); [ "$n" -gt 48 ] && n=48
export GROW=/workspace/tools/ours/vc_grow_seg_from_seed; N=$(python3 -c "import json;print(len(json.load(open('code/pl_band$B.json'))['S']['seeds']))"); n=$(( $(nproc) )); m=$(free -g | awk '/Mem/{print int(($2-45)/2)}'); c_=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null | awk '$1!="max"{print int($1/$2)}'); [ -n "$c_" ] && [ "$c_" -lt "$n" ] && n=$c_; [ "$n" -gt "$m" ] && n=$m; [ "$n" -gt 60 ] && n=60; echo "tracers $n"
g=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); P=$(( g / 11000 )); [ "$P" -lt 1 ] && P=1; [ "$P" -gt 4 ] && P=4; echo "readers $P"
( while true; do sleep 60; mkdir -p $J/out/logs; for l in out/*.log; do tail -c 3000 "$l" > $J/out/logs/$(basename $l); done; { date -u; uptime; free -g | sed -n 2p; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; ls out/maps | wc -l; du -sm /workspace/easy2; } > $J/out/logs/now.txt 2>&1; done ) &
# tracing on all cores, chunk after chunk
( k=0; for ((a=0; a<N; a+=16)); do c=e${B}c$k; k=$((k+1)); [ -f out/$c.traced ] && continue
  python3 -c "
import json;p=json.load(open('code/pl_band$B.json'));p['S']['seeds']=p['S']['seeds'][$a:$a+16];json.dump(p,open('code/pl_$c.json','w'))"
  for t in 1 2 3; do python3 -u code/trace9f.py code/pl_$c.json 1.0 $n > out/tr_$c.log 2>&1 && grep -q 'TRACE END' out/tr_$c.log && break; sleep 20; done
  python3 code/newselk.py $c > out/sel_$c.log 2>&1; python3 code/select9.py $c $V $UM code/tr_$c.tar out/t$c.npz >> out/sel_$c.log 2>&1 && mv out/t$c.npz out/s$c.npz; cp out/sel_$c.log out/tr_$c.log $J/out/; touch out/$c.traced
done; touch out/ALL_TRACED ) &
# reading as soon as a chunk is traced
while true; do W_=0; k=0; for ((a=0; a<N; a+=16)); do c=e${B}c$k; k=$((k+1)); [ -f out/$c.done ] && continue; [ -f out/$c.traced ] || { W_=1; continue; }
  if [ -f out/s$c.npz ]; then ps_=; for ((p=0; p<P; p++)); do python3 -u code/r9.py out/s$c.npz out/maps dl/lift vars=out,in cap=2500 part=$p/$P > out/r_${c}_$p.log 2>&1 & ps_="$ps_ $!"; done; ok=1; for q in $ps_; do wait $q || ok=0; done
    if [ $ok = 1 ]; then python3 code/count.py out/s$c.npz out/maps $J/out $c >> $J/out/counts.txt && touch out/$c.done; else W_=1; fi; else touch out/$c.done; fi; date -u; done
  [ -f out/ALL_TRACED ] && [ $W_ = 0 ] && break; sleep 10; done
date -u; echo JOB_END
