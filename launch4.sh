#!/bin/bash
# launch4.sh : one interruptible (bid) machine chosen for cores per dollar; copies job4/ and foliation_mem, starts it and leaves. It resumes after a pause and ends itself
set -u; source launch4.conf; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=8 -o BatchMode=yes"; mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C job
vastai search offers "num_gpus=1 reliability>0.98 disk_space>=$DISK cpu_ram>=$MINRAM verified=true rentable=true ${EXTRA:-}" --type bid -o dph_total --raw 2>/dev/null | jq -c --argjson m "$MAXBID" '[.[] | select(.min_bid != null and .min_bid * 1.5 <= $m and ((.cpu_name // "") | test("E5-[0-9]{4}( |$)| v2| v1|X5[0-9]{3}|E7-[0-9]{4}( |$)|Opteron|FX-") | not))] | sort_by(-([.cpu_cores_effective,64]|min) / (.min_bid + 0.04)) | unique_by(.machine_id) | sort_by(-([.cpu_cores_effective,64]|min) / (.min_bid + 0.04))' > /tmp/of.json; echo "OFFERS $(jq length /tmp/of.json)"
jq -r '.[:6][] | "OFFER \(.gpu_name) cores \(.cpu_cores_effective | floor) ram \(.cpu_ram / 1000 | floor) min_bid \(.min_bid) down \(.inet_down | floor) \(.cpu_name)"' /tmp/of.json
ON='[ -f /root/guard2.sh ] && (setsid nohup bash /root/guard2.sh > /dev/null 2>&1 < /dev/null &); [ -f /root/job/READY ] && bash /root/remote_start.sh; true'
for r in 0 1 2; do o=$(jq -c --argjson r $r '.[$r] // empty' /tmp/of.json); [ -n "$o" ] || break; oid=$(echo "$o" | jq -r .id); bid=$(echo "$o" | jq -r --argjson m "$MAXBID" '((([.min_bid * 2, .min_bid + 0.08, $m] | min) * 1000) | ceil) / 1000')
 C=$(echo "$o" | jq -r '.cpu_cores_effective | floor'); R=$(echo "$o" | jq -r '.cpu_ram / 1000 | floor')
 i=$(vastai create instance "$oid" --image "$IMAGE" --disk "$DISK" --ssh --direct --label "sct-$GITHUB_RUN_ID-$r" --bid_price "$bid" --onstart-cmd "$ON" --raw 2>/dev/null | jq -r '.new_contract // empty'); [ -n "$i" ] || { echo "MACHINE create failed"; continue; }
 echo "MACHINE $i $(echo "$o" | jq -r '.gpu_name') cores $C ram $R min_bid $(echo "$o" | jq -r .min_bid) bid $bid"; ok=; a=
 for k in $(seq 24); do if [ "$(vastai show instance "$i" --raw 2>/dev/null | jq -r '.actual_status // empty')" = running ]; then
   [ -n "$a" ] || { vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1; a=1; sleep 4; }
   url=$(vastai ssh-url "$i" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && { ok=1; break; }; fi; sleep 7; done
 if [ -n "$ok" ]; then tar cf - -C job4 . -C "$PWD" foliation_mem | ssh $O -p "$P" "$H" "mkdir -p /root/job/out && tar xf - -C /root/job && echo $C > /root/job/CORES && echo $R > /root/job/RAMGB && touch /root/job/READY" && scp $O -q -P "$P" remote_start.sh remote_pack.sh remote_guard.sh "$H:/root/" && g=$(ssh $O -p "$P" "$H" 'bash /root/remote_guard.sh; bash /root/remote_start.sh; sleep 2; ps -eo args | grep -c "^bash [r]un.sh"' | tr '\n' ' ') && echo "MACHINE $i $g"
   case "${g:-}" in *key:200*guard2:[1-9]*) echo "MACHINE $i started, on its own"; exit 0;; *) echo "MACHINE $i guard not proven";; esac; fi
 vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "MACHINE $i destroyed"; done
exit 3
