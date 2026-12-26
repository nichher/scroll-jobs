#!/bin/bash
# resumes by itself: every finished map is one file
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_PROGRESS_BARS=1 SLAB=/workspace; J=/root/job; R=/workspace/peek; mkdir -p $R/dl $J/out/deep $J/out/deepl; cd $R
[ -f /workspace/SETUP ] || { set -e
 apt-get update -qq; apt-get install -y -qq python3-pip git curl libgl1 libglib2.0-0 > /dev/null
 pip install -q --break-system-packages --ignore-installed torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
 pip install -q --break-system-packages numpy scipy tifffile blosc2 pillow imagecodecs huggingface_hub safetensors opencv-python-headless einops tqdm pyyaml requests matplotlib
 [ -d dl/lift/.git ] || git clone -q --filter=blob:limit=300k https://github.com/yupengtang/vesuvius-3d-ink.git dl/lift
 (cd dl/lift && git checkout -q ed4f05e5336252f7810efc821ca03fab2d207175 && python3 fetch_reader.py && python3 fetch_reader.py --reader reader-v3)
 mkdir -p dl/hec; for f in hecate.py hecate_9.6um.pth; do curl -sfL -o dl/hec/$f https://huggingface.co/scrollprize/hecate/resolve/main/$f; done
 python3 -c "from huggingface_hub import snapshot_download as s;s('YoussefMoNader/ink-8um-v8in',local_dir='dl/v8in')"
 sha256sum dl/lift/weights/*.pth dl/hec/* dl/v8in/model.safetensors > $J/out/weights.sha; touch /workspace/SETUP; set +e; }
mkdir -p code; cp $J/code/* code/; date -u; nvidia-smi --query-gpu=name --format=csv,noheader
G="hoff=-28:29:4 hin=-28:29:8 voff=-28:29:4 vin=-28:29:8"
python3 -u code/deep.py $J/in/p.npz 0826e_009 $J/out/deep off=-28:29:4 read=hec,v8,main moff=-28:29:4 min=-28:29:8 $G
python3 -u code/deep.py $J/in/p.npz 0826o_006 $J/out/deep off=-28:29:4 cells=180:560,280:560 read=hec,v8 $G
python3 -u code/deep.py $J/in/p.npz 0826e_007 $J/out/deep off=-28:29:4 read=hec,v8,main moff=-28:29:4 min=-28:29:8 $G
python3 -u code/deep.py $J/in/p.npz 0826k_002 $J/out/deep off=-28:29:4 cells=0:360,110:498 read=hec,v8,main moff=-28:29:4 min=-28:29:8 $G
python3 -u code/deep.py $J/in/p.npz 0826o_006 $J/out/deepl off=-28:29:4 cells=180:560,60:290 read=hec,v8,main moff=-28:29:4 min=-28:29:8 $G
date -u; echo JOB_END
