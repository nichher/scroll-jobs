# keep to the needed parts: the 2.4 um reader skips places that have a public map; saves traffic
cd /workspace/peek; [ -f out/.trim ] || { [ -f out/g.r9 ] && { touch out/.trim; cp /root/job/out/g.age /root/job/out/g1.age
python3 - <<'P'
import json,numpy as np,os
Z=np.load('out/g_24.npz');m=[x for x in json.loads(str(Z['meta'])) if x['id']=='T139'];np.savez_compressed('out/tt_24.npz',meta=json.dumps(m),**{k:Z[k] for k in Z.files if k.startswith('T139/')})
P
pkill -f 's24.py out/g_24'; touch out/b.done
setsid nohup bash -c 'python3 -u code/s24.py out/tt_24.npz out/m24 dl/villa3/ink-detection/optimized_inference ckpt/canon.ckpt stride=192 cap=12000 bs=8 vars=out,in > out/c_tt.log 2>&1; python3 code/fin.py tt out/tt_24.npz out/m24 out/m9 /root/job/out; while [ ! -f out/b.half ]; do sleep 10; done; python3 code/fin.py b out/b_24.npz out/m24 out/m9 /root/job/out' > out/side.log 2>&1 < /dev/null & 
echo TRIMMED; } || echo "not yet"; }
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev; free -g | sed -n 2p; du -sh /root/job/out | cut -f1
