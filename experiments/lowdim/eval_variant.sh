#!/usr/bin/env bash
# Evaluate an already trained low-dim policy under one variant (checkpoint, sampler, action steps, shifted test).
#
# Usage: experiments/lowdim/eval_variant.sh <task_key> <out_name> <tag> [option...]
#   out_name   folder under outputs/lowdim/ (e.g. cup_stacking_lowdim_r2 or cup_stacking_lowdim_r2_s2000)
#   tag        name of this variant; writes rollout_<tag>.jsonl, trace_<tag>.npz (failure analysis), eval_<tag>.log,
#              summary_<tag>.txt/json, compare_<tag>.txt
#   options    CKPT=<010000|...|last>   checkpoint (default last)
#              DDIM=<n|none>             DDIM steps (default 10; none = the trained DDPM sampler, 100 steps)
#              NAS=<n>                   n_action_steps at evaluation (default: as trained, 8)
#              PROFILE=<path>            collection profile applied to the eval env (shifted test)
#              EVAL=<file>               evaluation file (default eval/<task_key>_eval.py)
#              PUSH=<m>, POSERR=<m>      robustness tests: the hand is pushed / the positions are misreported
#                                        (scripts/cp/rollout_disturbances.py)
#              SEED=<n>                  evaluation seed (default 42)
#              PAIRED=1                  the same start states in every round for every policy (paired_rounds.py)
#              ROUNDS=<n>                episodes (default 256)
#              DATA=<name>               dataset/store name for compare (default: out_name without a _s<seed> suffix)
#              JOB=<name>                training job folder under outputs/train/ (default derived as below)
#   POLICY_TYPE (environment variable)   diffusion (default) | act
#   RUN_ROOT (environment variable)      folder of the training outputs (default outputs/train)
# The training job folder is outputs/train/lowdim_<out_name>_diffusion (with the variant suffix moved after
# "_diffusion"), the convention of run_round.sh.
set -euo pipefail
TASK_KEY=$1; OUT_NAME=$2; TAG=$3; shift 3
CKPT=last; DDIM=10; NAS=""; EVAL=""; PROFILE=""; PUSH=""; POSERR=""; SEED=42; ROUNDS=256; DATA=""; JOB=""; PAIRED=0
for kv in "$@"; do
  case $kv in
  CKPT=*) CKPT=${kv#CKPT=};; DDIM=*) DDIM=${kv#DDIM=};; NAS=*) NAS=${kv#NAS=};; PROFILE=*) PROFILE=${kv#PROFILE=};; EVAL=*) EVAL=${kv#EVAL=};;
  PAIRED=*) PAIRED=${kv#PAIRED=};;
  PUSH=*) PUSH=${kv#PUSH=};; POSERR=*) POSERR=${kv#POSERR=};;
  SEED=*) SEED=${kv#SEED=};; ROUNDS=*) ROUNDS=${kv#ROUNDS=};; DATA=*) DATA=${kv#DATA=};; JOB=*) JOB=${kv#JOB=};;
  *) echo "unknown option $kv"; exit 1;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
BASE=$(echo "$OUT_NAME" | sed -E 's/_s[0-9]+$//')
SUFFIX=${OUT_NAME#"$BASE"}
DATA=${DATA:-$BASE}
JOB=${JOB:-lowdim_${BASE}_diffusion${SUFFIX}}
OUT=$REPO/outputs/lowdim/$OUT_NAME
SPECS=$(cd "$REPO" && ls my_specs/$TASK_KEY/*.ttl | tr "\n" " ")
cd "$REPO"
CKPT_DIR="${RUN_ROOT:-outputs/train}/$JOB/checkpoints/$CKPT/pretrained_model"
[ -d "$CKPT_DIR" ] || { echo "missing $CKPT_DIR"; exit 1; }
ARGS=(--task "${EVAL:-eval/${TASK_KEY}_eval.py}" --policy_type "lerobot-${POLICY_TYPE:-diffusion}" --policy_checkpoint_path "$CKPT_DIR"
      --eval_rounds "$ROUNDS" --num_envs "${NUM_ENVS:-128}" --seed "$SEED" --log "$OUT/rollout_$TAG.jsonl" --trace "$OUT/trace_$TAG.npz"
      --headless --device cuda)
[ "$DDIM" != none ] && [ "${POLICY_TYPE:-diffusion}" = diffusion ] && ARGS+=(--ddim_steps "$DDIM")
[ -n "$NAS" ] && ARGS+=(--policy_action_horizon "$NAS")
[ -n "$PROFILE" ] && ARGS+=(--profile "$PROFILE")
[ "$PAIRED" = 1 ] && ARGS+=(--paired)
[ -n "$PUSH" ] && ARGS+=(--push "$PUSH")
[ -n "$POSERR" ] && ARGS+=(--pos_error "$POSERR")
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
log "eval variant $TAG: ckpt $CKPT, ddim $DDIM, nas ${NAS:-trained}, ${EVAL:+$EVAL, }profile ${PROFILE:-public}${PUSH:+, push $PUSH m}${POSERR:+, position error $POSERR m}, seed $SEED, $ROUNDS episodes"
sim python scripts/cp/rollout_lowdim.py "${ARGS[@]}" > "$OUT/eval_$TAG.log" 2>&1
grep "final success" "$OUT/eval_$TAG.log" | sed "s/^/[$TAG] /" | tee -a "$OUT/run.log"
load_tools
uv run --no-sync python scripts/store.py compare --store "stores/$DATA" --spec $SPECS \
  --rollout-log "$OUT/rollout_$TAG.jsonl" --format text --json "$OUT/compare_$TAG.json" > "$OUT/compare_$TAG.txt" 2>&1 || true
grep -E "In distribution on every axis" -A1 "$OUT/compare_$TAG.txt" | sed "s/^/[$TAG] /" | tee -a "$OUT/run.log" || true
uv run --no-sync python scripts/cp/summarize_rollouts.py "$OUT/rollout_$TAG.jsonl" --dataset "datasets/local/$DATA" \
  --json "$OUT/summary_$TAG.json" --label "$OUT_NAME/$TAG" > "$OUT/summary_$TAG.txt" 2>&1
