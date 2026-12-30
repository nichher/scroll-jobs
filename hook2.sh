# one time: start the PHerc0125 job again with the mended part_c.py (winding direction)
pkill -f "run.sh"; sleep 2; rm -f /root/job/DONE; echo "HOOK restarted $(date -u +%T)"
