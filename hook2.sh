cd /workspace/peek; [ -f out/.t7 ] || { touch out/.t7 out/PASS2; pkill -f code/pass2.sh; pkill -f code/s24_full.py; echo TRIMMED; }
{ [ -f out/PASS2 ] && [ -f out/PASS3 ]; } || { [ -f /root/job/DONE ] && touch /root/job/DONE; }
for f in out/r_co.log out/r_b.log out/pass4.log; do tail -n 1 $f | cut -c1-200 | sed "s#^#Mem $f #"; done; ls out/PASS3 2>/dev/null
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
