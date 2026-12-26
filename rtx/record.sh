#!/usr/bin/env bash
# Record an image dataset with the official recorder, in parts that survive an interruption.
#
# Usage: bash rtx/record.sh <task> <name> <episodes> [episodes per part (50)] [seed (7000)] [profile] [options]
#   task     cutlery_arrangement | toy_color_pick | toy_color_sequence
#   profile  start range (default: profiles/<task>/r1_wide.json; "-" = default)
#   options  state machine options (default: SM_OPTS_OF in common.sh; "none" = none)
#   Parts go to datasets/local/<name>_pNN; a finished part has a .complete file and is skipped when the
#   command is run again; an unfinished one is deleted and recorded again (at most one part is lost).
#   Merge on the training machine: scripts/cp/merge_lowdim.py <out> <name>_p00 <name>_p01 ...
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
TASK=$1; NAME=$2; TOTAL=$3; PART=${4:-50}; SEED=${5:-7000}; PROFILE=${6:--}; OPTS=${7:-${SM_OPTS_OF[$TASK]:-}}
[ "$OPTS" = none ] && OPTS=""
[ "$PROFILE" = - ] && PROFILE=profiles/$TASK/r1_wide.json
[ -f "$PROFILE" ] || { log "no such profile: $PROFILE"; exit 1; }
ENVS=${NUM_ENVS:-$(cat "$OUT/num_envs" 2>/dev/null || echo 16)}
SM=${SM_VARIANT:-${SM_OF[$TASK]}}
# LANE=i/n: this is process i of n that record the same dataset side by side (rtx/record_parallel.sh). It takes the parts
# i, i+n, i+2n, ...; <episodes> is then the number for this process.
I=0; N=1; [ -n "${LANE:-}" ] && { I=${LANE%/*}; N=${LANE#*/}; [ "$I" = 0 ] || unset CP_LIVE_DIR; }
K=$I; [ -n "${SLOT:-}" ] && { K=$SLOT${LANE:+-$I}; [ "$K" = 0 ] || unset CP_LIVE_DIR; }
kit_of "$K"
have=0; k=$I
while [ "$have" -lt "$TOTAL" ]; do
  D=datasets/local/${NAME}_p$(printf %02d $k)
  if [ -f "$D/.complete" ]; then have=$((have + $(episodes_in "$D"))); k=$((k+N)); continue; fi
  want=$((TOTAL - have)); [ "$want" -gt "$PART" ] && want=$PART
  rm -rf "$D"
  T0=$(date +%s)
  log "record $D: $want episodes, $TASK, SM $SM${OPTS:+ ($OPTS)}, $PROFILE, $ENVS envs, seed $((SEED + 100*k))"
  sim python scripts/datagen/generate.py --task "${TASK_ID[$TASK]}" --profile "$PROFILE" --sm_variant "$SM" --sm_opts "$OPTS" \
    --num_envs "$ENVS" --num_demos $((want * 4 + ENVS)) --target_saved "$want" --async_reset --stream_video h264 \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id "local/$(basename "$D")" --seed $((SEED + 100*k)) \
    --device cuda --enable_cameras --headless "${KIT[@]}" > "$OUT/record_$(basename "$D").log" 2>&1
  n=$(episodes_in "$D")
  if [ "$n" -gt 0 ] && grep -q "\[async\] done" "$OUT/record_$(basename "$D").log"; then
    touch "$D/.complete"; have=$((have + n)); s=$(( $(date +%s) - T0 ))
    log "$D: $n episodes in $s s ($(grep '\[async\] done' "$OUT/record_$(basename "$D").log" | tail -1 | cut -c1-120)); total $have/$TOTAL; $(du -sh "$D" | cut -f1)"
  else
    log "$D FAILED; last lines:"; grep -vi warning "$OUT/record_$(basename "$D").log" | tail -8; exit 1
  fi
  k=$((k+N))
done
log "record $NAME: $have episodes${LANE:+ (process $LANE)}"
