du -sm /workspace/bench/* /workspace/build /workspace/dl | tr '\n' ' '; echo
ps -eo pid,etime,time,args | grep -E 'bench.py|run.sh' | grep -v grep | cut -c1-120
for k in 1 2 3; do cat /proc/net/dev | awk 'NR>2{r+=$2}END{print r/1e6" MB in"}'; sleep 4; done
curl -s -o /dev/null -w '%{speed_download} B/s %{time_total} s %{time_namelookup} dns\n' 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/63/20/20'
find /workspace/bench -type f -newermt '-60 seconds' | wc -l
