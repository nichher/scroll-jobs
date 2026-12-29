#!/bin/bash
# A whole scroll on one machine with 24 GB and a large disk, every stage picked up where it stopped:
#   bash laptop_scroll.sh NAME SIZE(z,y,x) PREDICTION_URL AXIS_URL [HAND]
# Work and log are in $HOME/scroll_NAME; the log is copied to $LOGCOPY if that is set.
set -u; NAME=$1; export SIZE=$2 P=$3; AXURL=$4; export HAND=${5:-}
W=$HOME/scroll_$NAME; mkdir -p $W; cd $W; export ROOT=$W/fm RESUME=1 WORKERS=${WORKERS:-4}
say() { echo "$(date -u +%m-%dT%H:%M:%SZ) $*" | tee -a $W/status.txt; [ -n "${LOGCOPY:-}" ] && cp $W/status.txt "$LOGCOPY" 2>/dev/null; }
say "start $NAME size $SIZE; $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB, $(df -BG --output=avail $HOME | tail -1 | tr -d ' ') free"
if [ ! -d $W/venv ]; then python3 -m venv $W/venv 2>> $W/status.txt || { python3 -m pip install -q --user --break-system-packages virtualenv && python3 -m virtualenv -q $W/venv; } || { say "no python environment"; exit 3; }; fi
. $W/venv/bin/activate || { say "venv failed"; exit 3; }
[ -d $W/scroll-jobs/.git ] && git -C $W/scroll-jobs pull -q || git clone -q --depth 1 https://github.com/nichher/scroll-jobs $W/scroll-jobs || { say "clone failed"; exit 3; }
export GITHUB_WORKSPACE=$W/scroll-jobs; H=$GITHUB_WORKSPACE/foliation_mem
. $H/common.sh; [ -e $W/setup_done ] || { get_source >> $W/setup.log 2>&1 && touch $W/setup_done || { say "setup failed: $(tail -n 2 $W/setup.log | tr '\n' ' ')"; exit 3; }; }
ours; export SRC PYTHONPATH=$ROOT/ours; cd $ROOT
[ -s $W/axis.json ] || curl -sf -o $W/axis.json "$AXURL" || { say "no axis file"; exit 3; }
export AXIS=$W/axis.json; N=$(( (${SIZE%%,*} + 255) / 256 ))
stage() { # name, command...
  n=$1; shift; [ -e $W/done_$n ] && return 0; say "$n: start"
  if "$@" >> $W/$n.log 2>&1; then touch $W/done_$n; say "$n: done; $(grep -a -E 'peak|optimal|surfaces of|relations in' $W/$n.log | tail -n 1 | cut -c1-160)"; else say "$n: FAILED: $(tail -n 3 $W/$n.log | tr '\n' ' ' | cut -c1-300)"; exit 4; fi; }
( while sleep 600; do say "alive: $(ls work 2>/dev/null | grep -c patches) patch files, $(ls work 2>/dev/null | grep -c relations) relation files, $(ls work 2>/dev/null | grep -c surface) surface files, $(ls turns 2>/dev/null | wc -l) turn pieces, $(free -g | awk '/Mem/{print $3}') GB in use"; done ) & A=$!; trap "kill $A 2>/dev/null" EXIT
stage parts    python $H/part_c.py work 0 $((N - 1))
stage solve    python $H/stage_c.py work solve
stage surface  python $H/stage_c.py work surface 0 $((N - 1))
stage snap     python $H/stage_c.py work snap 0 $((N - 1))
WRITE=${WRITE:-20,250,0} stage turns python $H/stage_c.py work turns turns ${TURNS_GB:-14}
say "ALL DONE: $(ls turns | wc -l) entries in $ROOT/turns"
