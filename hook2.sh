# controls and core with the 9.6 um reader only
cd /workspace/peek; [ -f out/.t3 ] || { touch out/.t3; cp code/s24.py code/s24_full.py; echo 'print("left out")' > code/s24.py; echo TRIMMED; }
ls out/*.ok | wc -l | sed 's/^/Mem ok /'; ls out/SHEETS out/*.sel out/*.done 2>/dev/null | tr '\n' ' ' | sed 's/^/Mem /'; echo; for f in out/sel_*.log out/c_tt.log out/side.log out/r_c*.log; do [ -f $f ] && tail -n 1 $f | cut -c1-260 | sed "s#^#Mem $f #"; done
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
