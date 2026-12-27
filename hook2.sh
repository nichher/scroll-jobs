cd /workspace/peek; [ -f out/.t8 ] || { touch out/.t8; pkill -f code/pass4.sh; pkill -f 'code/r9.py'; cat > code/pass5.sh <<'P'
for p in 0 1 2 3 4; do python3 -u code/r9.py out/b_9.npz out/m9 dl/lift vars=out,in sep=1 cap=3000 part=$p/5 > out/r_b_$p.log 2>&1 & done; wait
mkdir -p out/none; python3 code/fin.py b out/b_24.npz out/none out/m9 /tmp && mv /tmp/b.age /root/job/out/R_b.age; touch out/PASS3
P
setsid nohup bash code/pass5.sh > out/pass5.log 2>&1 < /dev/null & echo TRIMMED; }
[ -f out/PASS3 ] || { [ -f /root/job/DONE ] && touch /root/job/DONE; }
ls out/m9/B_*_sep.npz | wc -l | sed 's/^/Mem out\/r_b pieces /'; tail -qn 1 out/r_b_*.log | cut -c1-120 | sed 's/^/Mem out\/r_b /'
