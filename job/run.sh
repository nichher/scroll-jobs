#!/bin/bash
nvidia-smi --query-gpu=name,memory.total --format=csv > out/gpu.txt; nproc >> out/gpu.txt
curl -s -o /dev/null -w '%{http_code} %{speed_download}\n' https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?max-keys=1 > out/net.txt
for i in $(seq 20); do echo $i >> out/count.txt; sleep 30; done
