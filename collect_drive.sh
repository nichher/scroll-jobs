#!/bin/bash
# short run: status of own machines, optional relabel / bid / fetch / destroy; settings in collect.conf
set -u; source collect.conf; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o BatchMode=yes"
mkdir -p ~/.ssh res && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C job
vastai show instances --raw > /tmp/i.json
own() { jq -e --argjson i "$1" '.[] | select(.id == $i and ((.label // "") | test("^sc[rw]-")))' /tmp/i.json > /dev/null; }
jq -r '.[] | select((.label // "") | test("^sc[rw]-")) | "OWN \(.id) \(.label) \(.gpu_name) \(.actual_status)/\(.cur_state) dph=\(.dph_total) hours=\(((now - (.start_date // now)) / 36 | floor) / 100)"' /tmp/i.json
for x in ${BIDS:-}; do own "${x%%:*}" && vastai change bid "${x%%:*}" --price "${x#*:}" > /dev/null 2>&1 && echo "BID $x"; done
for i in ${RELABEL:-}; do own "$i" && vastai label instance "$i" "scw-$i" > /dev/null 2>&1 && echo "LABEL $i"; done
get() { i=$1; vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1; for t in 1 2 3 4 5 6; do url=$(vastai ssh-url "$i" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && break; H=; sleep 5; done
  [ -n "$H" ] || { echo "GET $i not reachable"; return; }
  scp $O -q -P "$P" remote_start.sh remote_pack.sh remote_guard.sh "$H:/root/"; r=$(ssh $O -p "$P" "$H" 'bash /root/remote_guard.sh; bash /root/remote_start.sh; bash /root/remote_pack.sh' | tr '\n' ' '); echo "GET $i $r"
  [ -f diag.sh ] && ssh $O -p "$P" "$H" 'timeout 40 bash -s' < diag.sh 2>&1 | sed 's/^/GET diag /'
  ssh $O -p "$P" "$H" 'test -s /root/res.tar' && scp $O -q -P "$P" "$H:/root/res.tar" "res/$i.tar"; }
for i in ${GET:-}; do own "$i" && get "$i" & done; wait
for i in ${DESTROY:-}; do own "$i" && { vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "DESTROYED $i"; }; done
n=0; m=0; for i in ${IFALLSTOPPED:-}; do own "$i" || continue; n=$((n+1)); [ "$(vastai show instance "$i" --raw 2>/dev/null | jq -r .actual_status)" = running ] && m=1; done
[ "$n" -gt 0 ] && { [ $m = 0 ] && for i in $IFALLSTOPPED; do vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "DESTROYED $i"; done || echo "OWN one is running, kept"; }
sleep 6; echo "OWN LEFT $(vastai show instances --raw | jq '[.[] | select((.label // "") | test("^sc[rw]-"))] | length')"
echo "CREDIT $(vastai show user --raw | jq -r '.credit // "?"' | cut -c1-6)"
