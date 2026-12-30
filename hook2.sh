# one time: start the PHerc0125 job again (wider winding probe)
pkill -f "run.sh"; sleep 2; rm -f /root/job/DONE; echo "HOOK restarted $(date -u +%T)"
