#!/bin/bash
# resumes by itself: rounds, sheets and maps that exist are skipped
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1; J=/root/job; R=/workspace/peek; mkdir -p $R/dl $J/out/af/maps; cd $R
setup() { set -e
 apt-get update -qq; apt-get install -y -qq python3-pip git curl gcc libgl1 libglib2.0-0 libjemalloc2 libboost-program-options1.83.0 libopencv-core406t64 libopencv-imgproc406t64 libopencv-calib3d406t64 libceres4t64 libglog0v6t64 libblosc1 libblosc2-2t64 libcurl4t64 libtiff6 libsqlite3-0 > /dev/null || apt-get install -y -qq python3-pip git curl gcc libgl1 libglib2.0-0 libjemalloc2 libboost-program-options1.83.0 libopencv-dev libceres-dev libblosc1 libcurl4t64 > /dev/null
 python3 -c 'import torch, torchvision' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages --ignore-installed torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
 python3 -c 'import cv2, blosc2, imagecodecs, einops' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages numpy scipy tifffile blosc2 pillow imagecodecs huggingface_hub safetensors opencv-python-headless einops tqdm pyyaml requests matplotlib
 [ -d dl/lift/.git ] || git clone -q --filter=blob:limit=300k https://github.com/yupengtang/vesuvius-3d-ink.git dl/lift
 (cd dl/lift && git checkout -q ed4f05e5336252f7810efc821ca03fab2d207175 && python3 fetch_reader.py && python3 fetch_reader.py --reader reader-v3)
 sha256sum dl/lift/weights/*.pth > $J/out/weights.sha; touch /workspace/SETUP; }
for t in $(seq 12); do [ -f /workspace/SETUP ] && break; (setup); [ -f /workspace/SETUP ] || { echo "setup try $t failed"; sleep 20; }; done
mkdir -p code out/af_one/maps /workspace/tools /workspace/easy2/0826; cp $J/code/* code/; [ -d /workspace/tools/ours ] || tar xzf $J/in/tools-ours.tar.gz -C /workspace
[ -f code/libfollow.so ] || gcc -O3 -shared -fPIC -o code/libfollow.so code/follow.c
for f in $J/in/s*.npz; do [ -f out/$(basename $f) ] || cp $f out/; done
for n in A B C D; do [ -f out/af_one/${n}_r1.npz ] || cp $J/in/${n}_r1.npz out/af_one/; touch out/af_one/${n}_r1_read; done; [ -f out/af_one/state.json ] || cp $J/in/state.json out/af_one/
L=$(LD_LIBRARY_PATH=/workspace/tools/ours ldd /workspace/tools/ours/vc_grow_seg_from_seed | grep 'not found' | sort -u); echo "missing libs: ${L:-none}"; nproc; nvidia-smi --query-gpu=name --format=csv,noheader; date -u
export W=/workspace/easy2 OPENBLAS_NUM_THREADS=1
( while true; do sleep 45; cp -u out/af_one/*_r2.npz out/af_one/state.json out/af_one/*_r2.trace out/af_one/*_r2.sel out/*.log $J/out/af/ 2>/dev/null; for m in out/af_one/maps/*.npz; do b=$(basename "$m"); [ -f "$J/out/af/maps/$b" ] || { cp "$m" "$J/out/af/maps/$b.part" && mv "$J/out/af/maps/$b.part" "$J/out/af/maps/$b"; }; done; done ) 2>/dev/null &
S=$!
for t in 1 2 3 4 5; do python3 -c "
import sys,json;sys.path[:0]=['code'];import trace9 as T;from pathlib import Path
p=json.load(open('code/pl_0826m.json'))['0826'];T.fetch(p['key'],p['box'],Path('/workspace/easy2/0826'))" && break; sleep 20; done
n=$(nproc); [ "$n" -gt 40 ] && n=40
python3 -u code/autofollow.py code/af_places.json one rounds=2 cap=60 threads=$n > out/af_one.log 2>&1
sleep 100; kill $S; tail -n 5 out/af_one.log; date -u; echo JOB_END
