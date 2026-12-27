# second pass with the 2.4 um reader beside the first
cd /workspace/peek; [ -f out/.t4 ] || { touch out/.t4; cat > code/pass2.sh <<'P'
while [ ! -f out/SHEETS ]; do sleep 5; done
for t in ct_12 ct_1 co ct_14 ct_3; do [ -f out/${t}_24.npz ] || continue; for k in 1 2 3; do python3 -u code/s24_full.py out/${t}_24.npz out/m24 dl/villa3/ink-detection/optimized_inference ckpt/canon.ckpt stride=192 cap=30000 bs=8 vars=out,in >> out/c2_$t.log 2>&1 && break; sleep 5; done
 while [ ! -f out/$t.done ]; do sleep 5; done; python3 code/fin.py $t out/${t}_24.npz out/m24 out/m9 /root/job/out; done; touch out/PASS2
P
setsid nohup bash code/pass2.sh > out/pass2.log 2>&1 < /dev/null & echo TRIMMED; }
[ -f out/PASS2 ] || { [ -f /root/job/DONE ] && touch /root/job/DONE; }
ls out/*.ok | wc -l | sed 's/^/Mem ok /'; ls out/SHEETS out/*.sel out/*.done out/PASS2 2>/dev/null | tr '\n' ' ' | sed 's/^/Mem /'; echo; for f in out/sel_*.log out/r_c*.log out/c2_*.log out/pass2.log; do [ -f $f ] && tail -n 1 $f | cut -c1-300 | sed "s#^#Mem $f #"; done
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
