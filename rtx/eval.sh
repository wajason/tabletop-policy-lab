#!/usr/bin/env bash
# Evaluate an image policy with the official rollout (scripts/rollout.py), plus read-only traces.
#
# Usage: bash rtx/eval.sh <task> <checkpoint pretrained_model folder> <tag> [seed (42)] [episodes (256)] [n_action_steps]
#   Every counted episode has its own start state, drawn from the seed and its number (scripts/rollout.py), so all policies meet the
#   same starts and can be compared in pairs.
#   Without n_action_steps the checkpoint's own value is used (as scripts/rollout.py does).
#   Writes outputs/rtx/eval/<tag>/{rollout.jsonl,trace.npz,stdout.log} and one line to outputs/rtx/results.tsv.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
TASK=$1; CKPT=$2; TAG=$3; SEED=${4:-42}; EPS=${5:-256}; NAS=${6:-}
ENVS=${NUM_ENVS:-$(cat "$OUT/num_envs" 2>/dev/null || echo 16)}
PAIR=${PAIRED:-0}
D=$OUT/eval/$TAG; mkdir -p "$D"
[ -f "$D/.complete" ] && { log "eval $TAG already done: $(cat "$D/.complete")"; exit 0; }
TYPE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/config.json'))['type'])" "$CKPT")
T0=$(date +%s)
ARGS=(--task="eval/${TASK}_eval.py" --policy_type="lerobot-$TYPE" --policy_checkpoint_path="$CKPT" --device=cuda
      --enable_cameras --headless --eval_rounds="$EPS" --num_envs="$ENVS" --seed="$SEED")
kit_of "${SLOT:-0}"
[ -n "$NAS" ] && ARGS+=(--policy_action_horizon="$NAS")
log "eval $TAG: $TYPE $CKPT, seed $SEED, $EPS episodes, $ENVS envs, n_action_steps ${NAS:-checkpoint}, paired $PAIR"
sim python scripts/cp/rollout_traced.py --trace "$D/trace.npz" $([ "$PAIR" = 1 ] && echo --paired) -- "${ARGS[@]}" "${KIT[@]}" > "$D/stdout.log" 2>&1
RES=$(grep -oE "Final success rate: [0-9.]+ +\[[0-9]+/[0-9]+\]" "$D/stdout.log" | tail -1)
if [ -n "$RES" ]; then
  J=$(grep -oE "per-episode log: .*\.jsonl" "$D/stdout.log" | tail -1 | sed 's/.*log: //'); [ -f "$J" ] && cp "$J" "$D/rollout.jsonl"
  echo "$RES" > "$D/.complete"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date '+%F %H:%M')" "$TAG" "$TYPE" "$SEED" "$EPS" "${NAS:-ckpt}" "$RES" >> "$OUT/results.tsv"
  log "$TAG: $RES in $(( ($(date +%s) - T0) / 60 )) min"
else
  log "eval $TAG FAILED:"; grep -vi warning "$D/stdout.log" | tail -12; exit 1
fi
