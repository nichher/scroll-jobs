# order: controls and core first, the slow wide screen later
cd /workspace/peek; [ -f out/.t2 ] || { touch out/.t2 out/b.half; pkill -f 'r9.py out/b_9'; echo TRIMMED; }
ls out/*.ok | wc -l | sed 's/^/Mem ok /'; ls out/SHEETS out/*.sel 2>/dev/null | tr '\n' ' ' | sed 's/^/Mem /'; echo; tail -n 1 out/sel_*.log out/c_*.log out/side.log 2>/dev/null | grep -v '^$' | cut -c1-260 | sed 's/^/Mem /'
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
