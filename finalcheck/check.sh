#!/bin/bash
# the final code on today's main: builds, unit tests, same surfaces as the programs of the lock test
set -eo pipefail; export AGENTS_ALLOW_INSTALL=1; H=$(cd "$(dirname "$0")" && pwd); W=$HOME/fc; mkdir -p $W; cd $W; tar xf $H/tools.tar
git clone -q --filter=blob:none --sparse --no-checkout https://github.com/ScrollPrize/villa.git villa; cd villa; git sparse-checkout set volume-cartographer vc_reader vc_object_store; git checkout -q main; echo "main $(git log -1 --format='%h %cd')"; git apply --check $H/local-solver.patch && git apply $H/local-solver.patch && git apply $H/lock_final.diff && echo "APPLIES"; git add -A; git diff --cached --stat; git diff --cached --check && echo "no whitespace errors"; cd ..
(cd villa/volume-cartographer && bash scripts/install_build_deps.sh minimal-build) > deps.log 2>&1; sudo apt-get install -y -qq python3-numpy python3-scipy python3-pil > /dev/null
{ cmake -S villa/volume-cartographer -B b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBLA_VENDOR=OpenBLAS -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF -DVC_BUILD_PYTHON=OFF -DVC_READER_ENABLE_CUDA=OFF -DVC_TESTING=ON && cmake --build b --parallel 4 --target vc_grow_seg_from_seed test_local_solve test_merger_sheet_lock; } > b.log 2>&1 || { grep -m 20 -A8 error b.log; tail -5 b.log; exit 1; }
grep -A6 'warning' b.log | grep -A6 'LocalSolve\|GrowPatch.cpp' | head -20 || true; ok=0
for x in test_local_solve test_merger_sheet_lock; do $(find b -type f -name $x | head -1) > $x.txt 2>&1 && echo "$x OK $(grep -a 'test case' $x.txt | tail -1)" || { echo "$x FAILED"; ok=1; }; done
S="4042 2880 12178"; python3 $H/fetch.py $S; F=$(find b -type f -name vc_grow_seg_from_seed | head -1); export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
one() { rm -rf o/$1; mkdir -p o/$1; echo "{\"mode\": \"seed\", \"normal_grid_path\": \"$W/g\", \"generations\": 25, \"thread_limit\": 1, \"voxelsize\": 8.64, \"min_area_cm\": 0, \"cache_size\": 1000000000, \"z_min\": 11558, \"z_max\": 12798, \"local_solver\": \"$3\", \"merger_lock_enable\": $4}" > o/$1.json; $2 -v v.zarr -t o/$1 -p o/$1.json --rng-seed $5 --seed $S > o/$1.log 2>&1; (cd "$(dirname "$(find o/$1 -name x.tif | head -1)")" && python3 -c "
import numpy as np,hashlib;from PIL import Image
print(hashlib.sha256(np.stack([np.asarray(Image.open(a+'.tif')) for a in 'xyz']).tobytes()).hexdigest()[:16])"); }
for s in direct ceres; do for l in false true; do for r in 1 2; do a=$(LD_LIBRARY_PATH=tools/new one t tools/new/vc_grow_seg_from_seed $s $l $r); b=$(one f_${s}_${l}_$r $F $s $l $r); [ "$a" = "$b" ] && e=SAME || { e=DIFFERENT; ok=1; }; echo "$s lock $l rng $r: $a $b $e"; done; done; done
exit $ok
