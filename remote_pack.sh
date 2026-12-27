#!/bin/bash
# pack everything new in out/; prints the number of files
rm -f /root/res.tar; cd /root/job || exit 0; touch sent
find out -type f ! -name '*.part' -printf '%p %s %T@\n' | sort > now; comm -13 sent now | cut -d' ' -f1 > new
n=$(wc -l < new); if [ "$n" -gt 0 ]; then tar cf /root/res.tar -T new 2>/dev/null && cp now sent; fi
echo "$n"; [ -f DONE ] && echo DONE; exit 0
