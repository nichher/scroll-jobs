f=/workspace/code/bench.py; sed -i "s/in (('B', B, 8), ('D', D, 4), ('A', A, PAR), ('C', C, min(PAR, 40))):/in (('A', A, PAR), ('B', B, 8), ('D', D, 4), ('C', C, min(PAR, 40))):/" $f; grep -c "in (('A', A, PAR), ('B'" $f
p=$(ps -eo pid,args | awk '$2=="python3" && $5=="/workspace/bench" && $0 ~ /code\/bench.py/ {print $1}'); echo "bench pid ${p:-none}"; wc -l < /root/job/out/runs.jsonl
[ -n "$p" ] && kill $p; sleep 25; tail -3 /workspace/bench.log; lscpu | grep 'Model name'; nproc; head -3 /sys/fs/cgroup/cpu.max
