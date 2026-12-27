cd /workspace/peek; [ -f out/.t5 ] || { touch out/.t5; echo aW1wb3J0IHJlLHN5cwpzPW9wZW4oX19maWxlX18ucnNwbGl0KCcvJywxKVswXSsnL21rcHViLnB5JykucmVhZCgpCmE9cy5pbmRleCgiZm9yIGlkLGIgaW4gZGljdCgiKTtiPXMuaW5kZXgoIm5wLnNhdmV6X2NvbXByZXNzZWQoc3lzLmFyZ3ZbMV0iKQpzPXNbOmFdKyJmb3IgYix5IGluIGVudW1lcmF0ZShyYW5nZSgxOTUwLDg3MDAsMTM1MCkpOlxuICAgIHI9Y3V0KDEwNTAwLDEyNjUwLHksbWluKHkrMTQ1MCw4NzEwKSk7cHV0KGYnVV97Yn0nLFhbcl0sdltyXSxVLFYxLCdwNCcpXG4iK3NbYjpdCmV4ZWMoY29tcGlsZShzLCd1JywnZXhlYycpKQo= | base64 -d > code/mku.py; cat > code/pass3.sh <<'P'
python3 -u code/mku.py out/u.npz > out/u.log 2>&1; python3 code/conv.py out/u.npz out/u_24.npz out/u_9.npz >> out/u.log 2>&1
python3 -u code/r9.py out/u_9.npz out/m9 dl/lift vars=out,in sep=1 cap=2500 > out/r_u.log 2>&1; python3 code/fin.py u out/u_24.npz out/m24 out/m9 /root/job/out
while [ ! -f out/co.done ]; do sleep 5; done
python3 -u code/r9.py out/b_9.npz out/m9 dl/lift vars=out,in sep=1 cap=2500 > out/r_b2.log 2>&1; python3 code/fin.py b out/b_24.npz out/m24 out/m9 /root/job/out; touch out/PASS3
P
setsid nohup bash code/pass3.sh > out/pass3.log 2>&1 < /dev/null & echo TRIMMED; }
{ [ -f out/PASS2 ] && [ -f out/PASS3 ]; } || { [ -f /root/job/DONE ] && touch /root/job/DONE; }
ls out/*.ok | wc -l | sed 's/^/Mem ok /'; ls out/SHEETS out/*.sel out/*.done out/PASS? 2>/dev/null | tr '\n' ' ' | sed 's/^/Mem /'; echo; for f in out/sel_*.log out/r_[cu]*.log out/r_b2.log out/c2_*.log out/pass?.log; do [ -f $f ] && tail -n 1 $f | cut -c1-300 | sed "s#^#Mem $f #"; done
awk '/eth0/{print "RX GB",$2/1e9}' /proc/net/dev
