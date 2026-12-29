# after.sh STAGE RUN TRY : small results of a run to the branch foliation-results, then the next stage or another try. Needs GH_TOKEN; our code only.
stage=$1 run=$2 try=${3:-1}; R=nichher/scroll-jobs; cd $(mktemp -d)
has() { gh api "repos/$R/actions/runs/$1/artifacts?per_page=100" --jq '.artifacts[]|select(.expired|not)|.name' | grep -qx "$2"; }
note() { echo "$(date -u +%FT%TZ) $stage run $run try $try: $*" | tee -a note.txt; }
go() { note "starts $*"; gh workflow run "$@" -R $R --ref main || note "COULD NOT START $*"; }
gh api "repos/$R/actions/runs/$run/jobs?per_page=100" --jq '.jobs[]|[.name,.status,(.conclusion//"-"),.started_at,(.completed_at//"-")]|@tsv' > jobs.tsv
for n in fm-D-res fm-D-score fm-E-res fm-B-res fm-G-axis; do has $run $n && gh run download $run -R $R -n $n -D small/$n; done
if [ $stage = D ]; then
  L=${LAYERS:-$run}; S="${SURFS:-} $run"
  if ! has $L fm-D-layers; then
    note "solve did not finish: $(tail -2 small/fm-D-res/solve.log 2>/dev/null | cut -c1-200 | tr '\n' ' ') $(tail -1 small/fm-D-res/watch_solve.csv 2>/dev/null)"
    if [ $try -lt 3 ]; then go foliation_mem_d.yml -f try=$((try+1)) -f old=$run; else note "three tries, stopped"; fi
  else
    miss=""; for a in 0 6 12 18 24 30 36 42 48 54 60 66 72 78; do ok=; for r in $S; do has $r fm-D-surf-$a && ok=1; done; [ $ok ] || miss="$miss,$a"; done
    if [ -n "$miss" ] && [ $try -lt 3 ]; then note "surface parts missing: $miss"; go foliation_mem_d.yml -f try=$((try+1)) -f layers=$L -f surfs="$S" -f firsts="[${miss#,}]" -f snapfrom="${SNAPFROM:-}" -f write="${WRITE:-20,100,20000}"
    else note "layers $L, surfaces from $S, still missing: ${miss:-none}"; go foliation_mem_e.yml -f try=1 -f layers=$L -f surfs="$S" -f write="${WRITE:-20,100,20000}"; fi
  fi
elif [ $stage = E ]; then
  if has $run fm-E-done; then note "turns written"
  elif [ $try -lt 5 ]; then o=$OLD; has $run fm-E-turns && o=$run; go foliation_mem_e.yml -f try=$((try+1)) -f layers=$LAYERS -f surfs="$SURFS" -f old=$o -f write="${WRITE:-20,100,20000}"
  else note "five tries, stopped"; fi
fi
for q in 1 2 3 4 5; do  # several runs may push at the same time
  rm -rf b; if git ls-remote --exit-code -q https://github.com/$R foliation-results > /dev/null; then git clone -q --depth 1 -b foliation-results https://x-access-token:$GH_TOKEN@github.com/$R b; else git init -q -b foliation-results b; git -C b remote add origin https://x-access-token:$GH_TOKEN@github.com/$R; fi
  d=b/$stage-$run; mkdir -p $d; cp jobs.tsv note.txt $d/; cp -r small/. $d/ 2>/dev/null; find $d -size +3M -delete; cat note.txt >> b/LOG.txt
  git -C b add -A; git -C b -c user.name=foliation-job -c user.email=job@localhost commit -qm "$stage $run"; git -C b push -q origin foliation-results && break; sleep $((RANDOM % 20))
done
