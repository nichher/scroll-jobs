# keep more chunks in memory, so that neighbouring sheets do not fetch the same data again
f=/workspace/peek/code/s24.py; n=$(($(free -g | awk '/Mem/{print $7}')*250)); [ "$n" -gt 120000 ] && n=120000
sed -i "s/int(kw.get('cap', *[0-9]*))/$n/" $f /root/job/code/s24.py; grep -c "$n" $f; cat /sys/class/net/eth0/statistics/rx_bytes | awk '{print "RX GB",$1/1e9}'
