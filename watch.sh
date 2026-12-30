#!/bin/bash
# watchdog, every 20 minutes: a machine of ours whose job has failed, or has written nothing for 60 minutes, is destroyed, so that no idle machine is paid for.
# A finished job (out/ALLDONE) is left alone: its results still have to be fetched. A machine that lost its bid is left alone: it costs only its disk and comes back by itself.
set -u; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o BatchMode=yes"
mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C watch
vastai show instances --raw > /tmp/i.json
for i in $(jq -r '.[] | select((.label // "") | test("^sct-")) | .id' /tmp/i.json); do
  st=$(jq -r --argjson i "$i" '.[] | select(.id == $i) | "\(.actual_status)/\(.cur_state)"' /tmp/i.json); echo "OWN $i $st"
  [ "${st%%/*}" = running ] || continue
  vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1; H=
  for t in 1 2 3 4 5 6; do url=$(vastai ssh-url "$i" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && break; H=; sleep 5; done
  [ -n "$H" ] || { echo "WATCH $i not reachable, left alone"; continue; }
  r=$(ssh $O -p "$P" "$H" 'cd /root/job 2>/dev/null || { echo NOJOB; exit; }; [ -e out/ALLDONE ] && { echo ALLDONE; exit; }; f=out/status.txt; [ -s $f ] || { echo "NOSTATUS $(( ($(date +%s) - $(stat -c %Y /root/job)) / 60 ))"; exit; }; echo "AGE $(( ($(date +%s) - $(stat -c %Y $f)) / 60 ))"; grep -v " alive: " $f | tail -n 1' 2>/dev/null)
  echo "WATCH $i: $(echo "$r" | tr '\n' ' ' | cut -c1-300)"
  why=
  case "$r" in ALLDONE*|NOJOB*|"") ;; NOSTATUS*) [ "${r#NOSTATUS }" -gt 60 ] && why="no status after ${r#NOSTATUS } minutes" ;;
    *) age=$(echo "$r" | head -1 | cut -d' ' -f2); echo "$r" | tail -n 1 | grep -q "FAILED" && why="job failed"; [ "${age:-0}" -gt 60 ] && why="nothing written for $age minutes" ;; esac
  [ -n "$why" ] || continue
  ssh $O -p "$P" "$H" 'cd /root/job; tail -n 6 out/status.txt; tail -n 40 *.log out/*.log 2>/dev/null | cut -c1-300' 2>/dev/null | sed 's/^/LAST /'
  vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "DESTROYED $i ($why)"
done
echo "CREDIT $(vastai show user --raw | jq -r '.credit // "?"' | cut -c1-6)"
