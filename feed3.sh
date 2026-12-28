#!/bin/bash
# feed3.sh INSTANCE "PARTS..." : sends the named saved parts and the seam relations to a machine of ours, then lets its job go on
set -u; I=$1; source launch3.conf; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -o BatchMode=yes -o ServerAliveInterval=20"
mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 -C job
vastai show instances --raw | jq -e --argjson i "$I" '.[] | select(.id == $i and ((.label // "") | test("^sct-")))' > /dev/null || { echo "not ours"; exit 2; }
vastai attach ssh "$I" "$(cat ~/.ssh/id_ed25519.pub)" > /dev/null 2>&1
for t in 1 2 3 4 5 6; do url=$(vastai ssh-url "$I" 2>/dev/null | tail -1); H=$(echo "$url" | sed -E 's#ssh://([^:]+):([0-9]+).*#\1#'); P=$(echo "$url" | sed -E 's#.*:([0-9]+)$#\1#'); ssh $O -p "$P" "$H" true 2>/dev/null && break; H=; sleep 5; done
[ -n "$H" ] || { echo "not reachable"; exit 3; }
one() { a=$1; gh run download $PARTS -R nichher/scroll-jobs -n fm-C-part-$a -D in$a && ssh $O -p "$P" "$H" "cat > /root/fm/in/c$a.part && mv /root/fm/in/c$a.part /root/fm/in/c$a.tar.zst" < in$a/c$a.tar.zst && rm -r in$a && echo "part $a sent"; }
for a in $2; do while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 2; done; one $a & done; wait
for k in 11 23 47 53 71; do rm -rf in; gh run download $SEAMS -R nichher/scroll-jobs -n fm-C-seam-$k -D in || exit 4; n=$(printf 'relations%03d.npz' $k); scp $O -q -P "$P" in/$n "$H:/root/fm/seam/$n" || exit 4; done
n=$(ssh $O -p "$P" "$H" 'rm -f /root/fm/in/*.part; ls /root/fm/in/*.tar.zst | wc -l; ls /root/fm/seam | wc -l' | tr '\n' ' '); echo "on the machine: $n"
[ "$n" = "14 5 " ] && ssh $O -p "$P" "$H" 'touch /root/job/DATA_OK' && echo "DATA_OK"
