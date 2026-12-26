#!/usr/bin/env bash
# Record one image dataset with several processes at the same time. One recorder is limited by its single Python thread
# (measured on an L40S: 48 environments render 424 steps/s, but the recorder writes only 83), so more processes with fewer
# environments use the GPU better. Resumable like record.sh.
#
# Usage: bash rtx/record_parallel.sh <task> <name> <episodes> [processes (4)] [environments each (16)] [episodes per part (47)] [seed (7000)] [state machine options]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
TASK=$1; NAME=$2; TOTAL=$3; N=${4:-4}; E=${5:-16}; PART=${6:-47}; SEED=${7:-7000}
each=$(( (TOTAL + N - 1) / N )); T0=$(date +%s); P=()
for i in $(seq 0 $((N-1))); do
  LANE=$i/$N NUM_ENVS=$E bash rtx/record.sh "$TASK" "$NAME" $each "$PART" "$SEED" - "${8:-}" & P+=($!)
  sleep 12   # not all start-ups at once
done
bad=0; for p in "${P[@]}"; do wait "$p" || bad=$?; done
n=0; for d in datasets/local/"${NAME}"_p??; do [ -f "$d/.complete" ] && n=$((n + $(episodes_in "$d"))); done
log "record $NAME: $n episodes from $N processes in $(( $(date +%s) - T0 )) s"
exit $bad
