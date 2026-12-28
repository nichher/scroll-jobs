#!/bin/bash
# launch3.sh : creates one machine, copies job/, starts it and leaves. The machine works alone, resumes after a pause and ends itself
set -u; source launch3.conf; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=8 -o BatchMode=yes"; mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C job
data() { # the saved parts go through this runner to the machine, one at a time
 ssh $O -p "$P" "$H" 'mkdir -p /root/fm/in /root/fm/seam' || return 1
 for a in 0 6 12 18 24 30 36 42 48 54 60 66 72 78; do rm -rf in; gh run download $PARTS -R nichher/scroll-jobs -n fm-C-part-$a -D in || return 1; ssh $O -p "$P" "$H" "cat > /root/fm/in/c$a.part && mv /root/fm/in/c$a.part /root/fm/in/c$a.tar.zst" < in/c$a.tar.zst || return 1; echo "part $a sent"; done
 for k in 11 23 47 53 71; do rm -rf in; gh run download $SEAMS -R nichher/scroll-jobs -n fm-C-seam-$k -D in || return 1; n=$(printf 'relations%03d.npz' $k); scp $O -q -P "$P" in/$n "$H:/root/fm/seam/$n" || return 1; done
 ssh $O -p "$P" "$H" 'touch /root/job/DATA_OK'; }
vastai search offers "num_gpus=1 $GPUQ cuda_vers>=12.6 reliability>0.98 disk_space>=$DISK cpu_ram>=$MINRAM verified=true rentable=true ${EXTRA:-}" --type on-demand -o dph_total --raw 2>/dev/null | jq -c --argjson m "$MAXBID" '[.[] | select(.dph_total <= $m)] | sort_by(-((.dlperf // 1) * ([.cpu_cores_effective,24]|min)) / (.dph_total + 0.05)) | unique_by(.machine_id) | map(select(.gpu_name != "L40S")) | sort_by(-((.dlperf // 1) * ([.cpu_cores_effective,24]|min)) / (.dph_total + 0.05))' > /tmp/of.json; echo "OFFERS $(jq length /tmp/of.json)"
ON='[ -f /root/guard2.sh ] && (setsid nohup bash /root/guard2.sh > /dev/null 2>&1 < /dev/null &); [ -f /root/job/READY ] && bash /root/remote_start.sh; true'
for r in 0 1 2; do o=$(jq -c --argjson r $r '.[$r] // empty' /tmp/of.json); [ -n "$o" ] || break; oid=$(echo "$o" | jq -r .id); bid=$(echo "$o" | jq -r --argjson m "$MAXBID" '((([.min_bid * 4, .min_bid + 0.3, $m] | min) * 1000) | ceil) / 1000')
 i=$(vastai create instance "$oid" --image "$IMAGE" --disk "$DISK" --ssh --direct --label "sct-$GITHUB_RUN_ID-$r" --onstart-cmd "$ON" --raw 2>/dev/null | jq -r '.new_contract // empty'); [ -n "$i" ] || { echo "MACHINE create failed"; continue; }
 echo "MACHINE $i $(echo "$o" | jq -r '"\(.gpu_name) cores \(.cpu_cores_effective | floor) ram \(.cpu_ram / 1000 | floor) price \(.dph_total)"') bid $bid"; ok=; a=
 for k in $(seq 16); do if [ "$(vastai show instance "$i" --raw 2>/dev/null | jq -r '.actual_status // empty')" = running ]; then
   [ -n "$a" ] || { vastai attach ssh "$i" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1; a=1; sleep 4; }
   url=$(vastai ssh-url "$i" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && { ok=1; break; }; fi; sleep 7; done
 if [ -n "$ok" ]; then tar cf - -C job3 . -C "$PWD" foliation_mem | ssh $O -p "$P" "$H" 'mkdir -p /root/job/out && tar xf - -C /root/job && touch /root/job/READY' && scp $O -q -P "$P" remote_start.sh remote_pack.sh remote_guard.sh "$H:/root/" && g=$(ssh $O -p "$P" "$H" 'bash /root/remote_guard.sh; bash /root/remote_start.sh; sleep 2; ps -eo args | grep -c "^bash [r]un.sh"' | tr '\n' ' ') && echo "MACHINE $i $g"
   case "${g:-}" in *key:200*guard2:[1-9]*) echo "MACHINE $i started, on its own"; if data; then echo "MACHINE $i has its data"; exit 0; else echo "MACHINE $i data failed"; fi;; *) echo "MACHINE $i guard not proven";; esac; fi
 vastai destroy instance "$i" -y > /dev/null 2>&1 || vastai destroy instance "$i" > /dev/null 2>&1; echo "MACHINE $i destroyed"; done
exit 3
