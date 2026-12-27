#!/bin/bash
# run the job detached; starts it again after a pause
cd /root/job && [ -f READY ] || exit 1
if [ ! -f DONE ] && ! ps -eo args | grep -q '^bash [r]un.sh'; then (setsid nohup sh -c 'bash run.sh > out/run.log 2>&1; touch DONE' >/dev/null 2>&1 </dev/null &); fi
exit 0
