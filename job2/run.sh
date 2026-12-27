#!/bin/bash
# reads pieces of papyrus sheets with two public readers; resumes by itself
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; J=/root/job; R=/workspace/peek; mkdir -p $R/dl $R/ckpt $R/out $J/out; cd $R
CAP=$(($(free -g | awk "/Mem/{print \$7}")*250)); [ "$CAP" -gt 40000 ] && CAP=40000
V=54e1f07ad8097953035351f4b1db834ee1d59c99
setup() { set -e
 apt-get update -qq; apt-get install -y -qq python3-pip git curl gcc libgl1 libglib2.0-0 age > /dev/null
 python3 -c 'import torch, torchvision' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages --ignore-installed torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
 python3 -c 'import cv2, blosc2, imagecodecs, einops' 2>/dev/null || pip install -q --root-user-action=ignore --break-system-packages numpy scipy tifffile blosc2 pillow imagecodecs huggingface_hub safetensors opencv-python-headless einops tqdm pyyaml requests matplotlib
 [ -d dl/lift/.git ] || git clone -q --filter=blob:limit=300k https://github.com/yupengtang/vesuvius-3d-ink.git dl/lift
 (cd dl/lift && git checkout -q ed4f05e5336252f7810efc821ca03fab2d207175 && python3 fetch_reader.py && python3 fetch_reader.py --reader reader-v3)
 [ -d dl/villa3/.git ] || { git clone -q --filter=blob:none --sparse --no-checkout https://github.com/ScrollPrize/villa.git dl/villa3; (cd dl/villa3 && git sparse-checkout set ink-detection/optimized_inference && git checkout -q $V); }
 [ -f ckpt/canon.ckpt ] || { curl -fsL -o ckpt/canon.part https://huggingface.co/scrollprize/ink_canonical_2um/resolve/main/r152_3ddec_v2_l5_epoch13.ckpt; mv ckpt/canon.part ckpt/canon.ckpt; }
 touch /workspace/SETUP; }
date -u; for t in $(seq 12); do [ -f /workspace/SETUP ] && break; (setup); [ -f /workspace/SETUP ] || { echo "setup try $t failed"; sleep 20; }; done
mkdir -p code; cp $J/code/* code/; [ -f code/libfollow.so ] || gcc -O3 -shared -fPIC -o code/libfollow.so code/follow.c; nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -u; echo SETUP_OK
( while true; do sleep 45; { date -u; for l in out/*.log; do echo "== $l"; tail -n 2 "$l" | cut -c1-300; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime; } > $J/out/now.txt 2>&1; done ) &
# sheets on the CPU
( n=0; for z in 3125 5205 7285 9365 11445 13525 15605; do [ -f out/co_$z.ok ] || { (nice -n 5 python3 -u code/core_surf.py out/co_$z.tar $z $((z+2080)) > out/co_$z.log 2>&1 && touch out/co_$z.ok) & }; done
  for a in 1 3 12 14; do for z in 9000; do [ -f out/ct_${a}_$z.ok ] || { (nice -n 5 python3 -u code/core_surf.py out/ct_${a}_$z.tar $z $((z+2080)) $a > out/ct_${a}_$z.log 2>&1 && touch out/ct_${a}_$z.ok) & }; done; done; wait
  for g in co ct_1 ct_3 ct_12 ct_14; do [ -f out/$g.sel ] || { python3 - $g <<'P'
import sys,tarfile,glob,io
g=sys.argv[1];T=tarfile.open(f'out/all_{g}.tar','w');r=b''
for f in sorted(glob.glob(f'out/{g}_*.tar')):
    S=tarfile.open(f)
    for m in S.getmembers():
        b=S.extractfile(m).read()
        if m.name=='rec.jsonl':r+=b+b'\n';continue
        T.addfile(m,io.BytesIO(b))
i=tarfile.TarInfo('rec.jsonl');i.size=len(r.strip());T.addfile(i,io.BytesIO(r.strip()))
P
   cp code/nb_s.npz code/nb_$g.npz; python3 code/select9.py $g p4 9.6 out/all_$g.tar out/s_$g.npz min_cm2=0.8 > out/sel_$g.log 2>&1 && python3 code/conv.py out/s_$g.npz out/${g}_24.npz out/${g}_9.npz 0.3 >> out/sel_$g.log 2>&1; touch out/$g.sel; }; done; touch out/SHEETS ) &
C() { python3 -u code/s24.py out/$1_24.npz out/m24 dl/villa3/ink-detection/optimized_inference ckpt/canon.ckpt stride=192 cap=$CAP bs=${BS:-8} vars=$2 >> out/c_$1.log 2>&1; }
R9() { python3 -u code/r9.py out/$1_9.npz out/m9 dl/lift vars=$2 sep=1 cap=2500 >> out/r_$1.log 2>&1; }
F() { python3 code/fin.py $1 out/$1_24.npz out/m24 out/m9 $J/out && touch out/$1.done; }
[ -f out/pub.npz ] || python3 -u code/mkpub.py out/pub_.npz > out/pub.log 2>&1 && [ -f out/pub_.npz ] && mv out/pub_.npz out/pub.npz
python3 - <<'P'
import json,numpy as np
Z=np.load('out/pub.npz');M=json.loads(str(Z['meta']))
for t,s in(('g',lambda i:i[0] in 'GT'),('b',lambda i:i[0]=='B')):
    m=[x for x in M if s(x['id'])];np.savez_compressed(f'out/p_{t}.npz',meta=json.dumps(m),**{k:Z[k] for k in Z.files if k!='meta' and k.split('/')[0] in [x['id'] for x in m]})
P
for t in g b; do python3 code/conv.py out/p_$t.npz out/${t}_24.npz out/${t}_9.npz; done
[ -f out/g.done ] || { R9 g out,in,shuf; [ -f out/g.r9 ] || { F g; rm -f out/g.done; touch out/g.r9; }; C g out,in,out_shuf; F g; }; date -u
while [ ! -f out/SHEETS ]; do [ -f out/b.half ] || { R9 b out,in; touch out/b.half; }; sleep 10; done; tail -n 1 out/sel_*.log; date -u
for t in ct_12 ct_1 ct_14 ct_3 co; do [ -f out/$t.done ] || [ ! -f out/${t}_24.npz ] || { R9 $t out,in; C $t out,in; F $t; }; date -u; done
[ -f out/b.done ] || { python3 - <<'P'
import json,os,numpy as np
from scipy import ndimage as nd
src=open('code/fa_frozen.py').read();ns={'np':np,'nd':nd};px=2*9.6/1000;exec(f'px={px}\n'+src[src.index('def comps'):src.index('R={}')],ns);Z=np.load('out/b_24.npz');keep=[]
for m in json.loads(str(Z['meta'])):
    q=np.load(f"out/m9/{m['id']}_sep.npz");b={}
    for o in('out','in'):
        c,_=ns['comps'](q[o+'_reader-v3']);xy=np.array([[k['c']*px+k['w']/2,k['r']*px+k['h']/2] for k in c]).reshape(-1,2);b[o]=max([int(((abs(xy[:,0]-x)<=6)&(abs(xy[:,1]-y)<=11)).sum()) for x,y in xy],default=0)
    if max(b.values())>=3:keep.append(m)
np.savez_compressed('out/bs_24.npz',meta=json.dumps(keep),**{k:Z[k] for k in Z.files if k!='meta' and k.split('/')[0] in [m['id'] for m in keep]})
P
 python3 -u code/s24.py out/bs_24.npz out/m24 dl/villa3/ink-detection/optimized_inference ckpt/canon.ckpt stride=192 cap=$CAP bs=${BS:-8} vars=out,in,in_shuf >> out/c_b.log 2>&1; F b; }
cp out/sel_*.log $J/out/; date -u; echo JOB_END
