#!/bin/bash
# the machine ends itself without help: own key tested by a harmless read; second guard 100 min after the job is done, hard end after LIM hours
E=$(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(API_KEY|ID)='); [ -n "${CONTAINER_API_KEY:-}" ] || eval "$(echo "$E" | sed 's/^/export /')"
[ -f /root/.g_env ] || (umask 077; printf 'K=%s\nI=%s\n' "${CONTAINER_API_KEY:-}" "${CONTAINER_ID:-}" > /root/.g_env)
command -v curl > /dev/null || { apt-get update -qq; apt-get install -y -qq curl; } > /dev/null 2>&1
. /root/.g_env; c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $K" "https://console.vast.ai/api/v0/instances/$I/"); echo "key:$c oldguard:$(pgrep -fc 'sleep [0-9]{4,}')"
cat > /root/guard2.sh <<'G'
. /root/.g_env; T0=$(cat /root/.t0 2>/dev/null || { date +%s | tee /root/.t0; })
LIM=$(cat /root/job/LIM 2>/dev/null || echo 5)
while sleep 60; do n=$(date +%s); d=0; [ -f /root/job/DONE ] && d=$(stat -c %Y /root/job/DONE)
 if [ "$n" -gt $((T0 + LIM * 3600)) ] || { [ "$d" -gt 0 ] && [ "$n" -gt $((d + 6000)) ]; }; then curl -s -X DELETE -H "Authorization: Bearer $K" "https://console.vast.ai/api/v0/instances/$I/" > /root/guard2.log 2>&1; fi; done
G
pgrep -f guard2.sh > /dev/null || (setsid nohup bash /root/guard2.sh > /dev/null 2>&1 < /dev/null &); sleep 1; echo "guard2:$(pgrep -fc guard2.sh)"
