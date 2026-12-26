#!/bin/bash
# drive.sh start | tick N : runs on the GitHub runner. The log gets instance ids and counts only
set -u; source job.conf; L=scr-$GITHUB_RUN_ID; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o BatchMode=yes"
find_ssh() { url=$(vastai ssh-url "$1" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); [ -n "$H" ] && ssh $O -p "$P" "$H" true 2>/dev/null; }
if [ "$1" = start ]; then
  vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)" -y --raw 2>/dev/null | jq -r '.id // .key.id // empty' > /tmp/kid || true
  vastai search offers "num_gpus=1 gpu_name=$GPU cuda_vers>=12.6 reliability>0.97 inet_down>=300 disk_space>=$DISK cpu_ram>=$MINRAM verified=true rentable=true ${EXTRA:-}" --type bid -o dph_total --raw > /tmp/of.json 2>/dev/null
  for r in 0 1 2; do
    o=$(jq -c --argjson r $r --argjson m "$MAXBID" '[.[] | select(.min_bid != null and .min_bid * 1.15 <= $m)] | .[$r] // empty' /tmp/of.json); [ -n "$o" ] || { echo "no offer under the limit (offers seen: $(jq length /tmp/of.json))"; exit 2; }
    oid=$(echo "$o" | jq -r .id); bid=$(echo "$o" | jq -r '(.min_bid * 1.15 * 1000 | ceil) / 1000')
    guard="(sleep $((MINUTES * 60 + 900)); curl -s -X DELETE -H \"Authorization: Bearer \$CONTAINER_API_KEY\" https://console.vast.ai/api/v0/instances/\$CONTAINER_ID/) > /dev/null 2>&1 &"
    i=$(vastai create instance "$oid" --image "$IMAGE" --disk "$DISK" --ssh --direct --label "$L-0" --bid_price "$bid" --onstart-cmd "$guard" --raw 2>/dev/null | jq -r '.new_contract // empty'); [ -n "$i" ] && break
  done
  [ -n "${i:-}" ] || { echo "create failed"; exit 2; }
  echo "$i" > /tmp/iid; echo "instance $i bid $bid"
  for k in $(seq 60); do
    if [ "$(vastai show instance "$i" --raw 2>/dev/null | jq -r '.actual_status // empty')" = running ]; then
      [ -f /tmp/att ] || { vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" >/dev/null 2>&1; touch /tmp/att; sleep 5; }
      find_ssh "$i" && break; fi; sleep 10; H=
  done
  [ -n "${H:-}" ] || { echo "never reachable"; exit 3; }
  tar cf - -C job . | ssh $O -p "$P" "$H" 'mkdir -p /root/job/out && tar xf - -C /root/job && touch /root/job/READY'
  scp $O -q -P "$P" remote_start.sh remote_pack.sh "$H:/root/"; ssh $O -p "$P" "$H" 'bash /root/remote_start.sh' && echo "started"
  date +%s > /tmp/t0
else
  [ -f /tmp/iid ] && [ -f /tmp/t0 ] && [ ! -f /tmp/fin ] || exit 0
  i=$(cat /tmp/iid); n=0; E=$(( $(date +%s) + ${TICK:-540} )); left=$(( $(cat /tmp/t0) + MINUTES * 60 ))
  while [ "$(date +%s)" -lt "$E" ]; do
    sleep 30; if ! find_ssh "$i"; then echo "tick $2: not reachable"; continue; fi
    ssh $O -p "$P" "$H" 'bash /root/remote_start.sh; test -f /root/job/DONE' && break
    [ "$(date +%s)" -lt "$left" ] || break
  done
  if find_ssh "$i"; then r=$(ssh $O -p "$P" "$H" "bash /root/remote_pack.sh"); echo "tick $2: files $(echo "$r" | head -1)"; mkdir -p res; [ "$(echo "$r" | head -1)" != 0 ] && scp $O -q -P "$P" "$H:/root/res.tar" "res/$2.tar"; echo "$r" | grep -q DONE && touch /tmp/fin; fi
  [ "$(date +%s)" -lt "$left" ] || touch /tmp/fin
fi
exit 0
