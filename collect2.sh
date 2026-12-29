#!/bin/bash
# short run: status of own machines, optional relabel / bid / fetch / destroy; settings in collect2.conf
set -u; source collect2.conf; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o BatchMode=yes"
mkdir -p ~/.ssh res && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C job
vastai show instances --raw > /tmp/i.json
own() { jq -e --argjson i "$1" '.[] | select(.id == $i and ((.label // "") | test("^sct-")))' /tmp/i.json > /dev/null; }
jq -r '.[] | select((.label // "") | test("^sct-")) | "OWN \(.id) \(.label) \(.gpu_name) \(.actual_status)/\(.cur_state) dph=\(.dph_total) down=\(.inet_down_cost) gb=\(.inet_down_billed) hours=\(((now - (.start_date // now)) / 36 | floor) / 100)"' /tmp/i.json
for x in ${BIDS:-}; do own "${x%%:*}" && vastai change bid "${x%%:*}" --price "${x#*:}" > /dev/null 2>&1 && echo "BID $x"; done
for i in ${RELABEL:-}; do own "$i" && vastai label instance "$i" "sct-$i" > /dev/null 2>&1 && echo "LABEL $i"; done
get() { i=$1; vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1; for t in 1 2 3 4 5 6; do url=$(vastai ssh-url "$i" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && break; H=; sleep 5; done
  [ -n "$H" ] || { echo "GET $i not reachable"; return; }
  scp $O -q -P "$P" remote_start.sh remote_pack.sh remote_guard.sh "$H:/root/"; [ -s hook2.sh ] && ssh $O -p "$P" "$H" 'bash -s' < hook2.sh; r=$(ssh $O -p "$P" "$H" 'bash /root/remote_guard.sh; bash /root/remote_start.sh; bash /root/remote_pack.sh' | tr '\n' ' '); echo "GET $i $r"
  ssh $O -p "$P" "$H" 'test -s /root/res.tar' && scp $O -q -P "$P" "$H:/root/res.tar" "res/$i.tar"; }
for i in ${GET:-}; do own "$i" && get "$i" & done; wait
for i in ${DESTROY:-}; do own "$i" && { vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "DESTROYED $i"; }; done
n=0; m=0; for i in ${IFALLSTOPPED:-}; do own "$i" || continue; n=$((n+1)); [ "$(vastai show instance "$i" --raw 2>/dev/null | jq -r .actual_status)" = running ] && m=1; done
[ "$n" -gt 0 ] && { [ $m = 0 ] && for i in $IFALLSTOPPED; do vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "DESTROYED $i"; done || echo "OWN one is running, kept"; }
echo "ALL INSTANCES ON THE ACCOUNT $(jq length /tmp/i.json)"
sleep 6; echo "OWN LEFT $(vastai show instances --raw | jq '[.[] | select((.label // "") | test("^sct-"))] | length')"
echo "CREDIT $(vastai show user --raw | jq -r '.credit // "?"' | cut -c1-6)"
