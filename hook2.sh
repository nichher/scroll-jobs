cd /workspace/peek; [ -f out/.t6 ] || { touch out/.t6; cp code/s24_full.py code/s24.py; pkill -f code/pass3.sh; pkill -f 'code/r9.py'; rm -f out/PASS3; cat > code/pass4.sh <<'P'
[ -f out/u_9.npz ] || { python3 -u code/mku.py out/u.npz > out/u.log 2>&1; python3 code/conv.py out/u.npz out/u_24.npz out/u_9.npz >> out/u.log 2>&1; }
for t in ct_12 ct_14 ct_1 ct_3 u co b; do for k in 1 2 3; do python3 -u code/r9.py out/${t}_9.npz out/m9 dl/lift vars=out,in sep=1 cap=2500 > out/r_$t.log 2>&1 && break; sleep 4; done
 cp out/${t}_24.npz out/q_24.npz; mkdir -p out/none; python3 code/fin.py $t out/q_24.npz out/none out/m9 /tmp && mv /tmp/$t.age /root/job/out/R_$t.age; done; touch out/PASS3
P
setsid nohup bash code/pass4.sh > out/pass4.log 2>&1 < /dev/null & echo TRIMMED; }
{ [ -f out/PASS2 ] && [ -f out/PASS3 ]; } || { [ -f /root/job/DONE ] && touch /root/job/DONE; }
ls out/PASS? 2>/dev/null | tr '\n' ' ' | sed 's/^/Mem /'; echo; for f in out/r_[cub]*.log out/c2_*.log out/pass?.log; do [ -f $f ] && tail -n 1 $f | cut -c1-300 | sed "s#^#Mem $f #"; done
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
