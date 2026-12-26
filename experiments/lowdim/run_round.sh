#!/usr/bin/env bash
# One round of the low-dim track: record -> audit -> ingest/verify -> train -> evaluate -> compare.
#
# Usage: experiments/lowdim/run_round.sh <task_key> <round> <profile> <sm_variant> <record_seed> [stage...]
#   task_key   cup_stacking | cutlery_arrangement | toy_blocks_collection | toy_color_pick
#   round      a name, e.g. r0 (dataset local/<task_key>_lowdim_<round>)
#   profile    profiles/<task_key>/<x>.json
#   sm_variant v1 | v2 | v3 | v4 | v5 (v3, v5: cutlery only)
#   stage      any of: record verify train eval compare (default: all, in this order)
#
# Fixed settings (same for every round, so that rounds differ only in their data):
#   200 saved episodes; Diffusion Policy (LeRobot defaults: n_obs_steps 2, horizon 16, n_action_steps 8),
#   batch 128, 40k steps, training seed 1000; evaluation on the public eval file, seed 42, 256 episodes,
#   DDIM sampling with 10 steps.
#
# Ablation knobs (environment variables; the defaults reproduce the main rounds):
#   SM_OPTS     state machine options for recording, e.g. "disturb=0.03"
#   ENV_FRAME   world | robot: frame of the object positions given to the policy (default world; robot = relative
#               to the robot base, see scripts/cp/convert_env_frame.py)
#   EE_FEATURES 1: add the hand position and object-minus-hand vectors to the environment state; 2: also each object's yaw
#               (lowdim_obs.py)
#   TRAIN_SEED  training seed (default 1000)
#   TRAIN_STEPS training steps (default 40000); SAVE_FREQ checkpoint interval (default 10000)
#   NUM_SAVED   episodes to record (default 200); DART_SIGMA DART noise on the executed arm targets (default 0)
#   VARIANT     suffix of the job and output folder, so that a second training of the same data does not
#               overwrite the first (e.g. VARIANT=_s2000 with TRAIN_SEED=2000 and stages "train eval compare")
#   RESUME      1: continue an interrupted training from checkpoints/last (Adam, scheduler and RNG state are
#               restored by lerobot-train --resume) instead of starting over
#   FRESH_RECORD 1: discard an unfinished recording (datasets/local/<name>.parts) instead of resuming it. By default
#               an interrupted record stage continues where it stopped (scripts/cp/segmented_dataset.py)
#   NUM_ENVS    parallel environments for recording and evaluation (default 32; one simulator with 128 is about ten
#               times faster than several with 32)
#   TRAIN_ARGS  extra lerobot-train flags, e.g. "--policy.down_dims=[256,512,1024]"
#   TRAINER     lerobot (default) | ema (scripts/cp/train_ema.py: EMA of the weights; batches are gathered in GPU
#               memory, scripts/cp/memory_loader.py, with the same contents as LeRobot's loader)
#   POLICY_TYPE diffusion (default) | act (then TRAIN_ARGS usually sets the chunk size)
#   RUN_ROOT    folder of the training outputs (default outputs/train)
#   KEEP_CKPTS  checkpoint steps to keep (e.g. "020000"); all others older than the last are deleted during
#               training, and the Adam state of the final checkpoint after it (scripts/cp/prune_ckpts.py)
set -euo pipefail
TASK_KEY=$1; ROUND=$2; PROFILE=$3; SM=$4; RSEED=$5; shift 5
STAGES=${*:-"record verify train eval compare"}
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
declare -A TASK_ID=([cup_stacking]=HCIS-CupStacking-SingleArm-v0 [cutlery_arrangement]=HCIS-CutleryArrangement-SingleArm-v0 [toy_blocks_collection]=HCIS-ToyBlocksCollection-SingleArm-v0 [toy_color_pick]=HCIS-ToyColorPick-SingleArm-v0)
NAME=${TASK_KEY}_lowdim_${ROUND}
DS=datasets/local/$NAME
SM_OPTS=${SM_OPTS:-}
ENV_FRAME=${ENV_FRAME:-world}
EE_FEATURES=${EE_FEATURES:-0}
TRAIN_SEED=${TRAIN_SEED:-1000}
TRAIN_STEPS=${TRAIN_STEPS:-40000}
NUM_SAVED=${NUM_SAVED:-200}
DART_SIGMA=${DART_SIGMA:-0}
SAVE_FREQ=${SAVE_FREQ:-10000}
VARIANT=${VARIANT:-}
RESUME=${RESUME:-0}
KEEP_CKPTS=${KEEP_CKPTS:-}
FRESH_RECORD=${FRESH_RECORD:-0}
NUM_ENVS=${NUM_ENVS:-32}
TRAIN_ARGS=${TRAIN_ARGS:-}
TRAINER=${TRAINER:-lerobot}
POLICY_TYPE=${POLICY_TYPE:-diffusion}
RUN_ROOT=${RUN_ROOT:-outputs/train}
[ "$TRAINER" = ema ] && TRAIN_CMD="python scripts/cp/train_ema.py --in_memory" || TRAIN_CMD="lerobot-train"
JOB=lowdim_${NAME}_diffusion${VARIANT}  # VARIANT also names non-default policies, e.g. VARIANT=_act
OUT=$REPO/outputs/lowdim/$NAME$VARIANT
SPECS=$(cd "$REPO" && ls my_specs/$TASK_KEY/*.ttl | tr '\n' ' ')  # every axis with a spec for this task (toy_color_pick adds task_target)
mkdir -p "$OUT"
cd "$REPO"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

for stage in $STAGES; do
  case $stage in
  record)
    log "record $NAME ($PROFILE, $SM, seed $RSEED, sm_opts '$SM_OPTS', env_frame $ENV_FRAME, ee_features $EE_FEATURES, dart $DART_SIGMA, $NUM_SAVED episodes)"
    rm -rf "$DS"
    TRIM=""; [ "$SM" != v1 ] && TRIM="--trim"
    EE=""; [ "$EE_FEATURES" != 0 ] && EE="--ee_features $EE_FEATURES"
    FRESH=""; [ "$FRESH_RECORD" = 1 ] && FRESH="--fresh"
    [ -f "$DS.parts/progress.json" ] && [ -z "$FRESH" ] && log "resuming the unfinished recording in $DS.parts"
    sim python scripts/cp/record_lowdim.py --task "${TASK_ID[$TASK_KEY]}" --profile "$PROFILE" \
      --sm_variant "$SM" --sm_opts "$SM_OPTS" --env_frame "$ENV_FRAME" $EE --dart_sigma "$DART_SIGMA" $TRIM --num_episodes $((NUM_SAVED * 8)) --target_saved "$NUM_SAVED" --num_envs "$NUM_ENVS" --seed "$RSEED" \
      --repo_id "local/$NAME" $FRESH --headless --device cuda >> "$OUT/record.log" 2>&1
    tr '\r' '\n' < "$OUT/record.log" | grep "\[record\]" | tail -2 | tee -a "$OUT/run.log"
    ;;
  verify)
    load_tools
    log "audit + ingest + verify"
    uv run --no-sync python scripts/cp/audit_demos.py --dataset "$DS" --json "$OUT/audit.json" > "$OUT/audit.txt" 2>&1
    rm -rf "stores/$NAME"
    uv run --no-sync python scripts/store.py ingest --dataset "$DS" > "$OUT/ingest.txt" 2>&1
    uv run --no-sync python scripts/store.py verify --store "stores/$NAME" --spec $SPECS --format text \
      --json "$OUT/verify.json" > "$OUT/verify.txt" 2>&1 || true
    grep -E "RESULT|covered|references seen" "$OUT/verify.txt" | tee -a "$OUT/run.log"
    ;;
  train)
    load_tools
    RUN=$RUN_ROOT/$JOB
    if [ "$RESUME" = 1 ] && [ -f "$RUN/checkpoints/last/training_state/optimizer_state.safetensors" ]; then
      log "resume $JOB from step $(tr -dc 0-9 < "$RUN/checkpoints/last/training_state/training_step.json")"
      TLOG=$OUT/train_resume.log
      uv run --no-sync $TRAIN_CMD --config_path="$RUN/checkpoints/last/pretrained_model/train_config.json" \
        --resume=true --output_dir="$RUN" > "$TLOG" 2>&1 &
    else
      # on a shared GPU: wait until there is room (a local script, not part of the repository)
      gpu_gate 7000 "$JOB"
      log "train $JOB ($POLICY_TYPE, $TRAINER, seed $TRAIN_SEED, $TRAIN_STEPS steps, $TRAIN_ARGS)"
      rm -rf "$RUN" "$OUT/train_resume.log"
      TLOG=$OUT/train.log
      uv run --no-sync $TRAIN_CMD --dataset.repo_id="local/$NAME" --dataset.root="$DS" --policy.type=$POLICY_TYPE $TRAIN_ARGS \
        --policy.device=cuda --policy.push_to_hub=false --output_dir="$RUN" --job_name="$JOB" \
        --wandb.enable=false --batch_size=128 --steps="$TRAIN_STEPS" --save_freq="$SAVE_FREQ" --log_freq=200 --num_workers=8 \
        --seed="$TRAIN_SEED" > "$TLOG" 2>&1 &
    fi
    TP=$!
    # delete superseded checkpoints while training runs (2.8 GB each)
    ( while kill -0 $TP 2>/dev/null; do sleep 120; uv run --no-sync python scripts/cp/prune_ckpts.py "$RUN" --keep $KEEP_CKPTS > /dev/null 2>&1 || true; done ) &
    wait $TP
    uv run --no-sync python scripts/cp/prune_ckpts.py "$RUN" --final --keep $KEEP_CKPTS | tee -a "$OUT/run.log"
    LOGS=("$OUT/train.log"); [ -f "$OUT/train_resume.log" ] && LOGS+=("$OUT/train_resume.log")
    cat "${LOGS[@]}" > "$OUT/train_full.log"
    uv run --no-sync python scripts/cp/parse_train_log.py "$OUT/train_full.log" --labels "$NAME" --csv-dir "$OUT" | tee -a "$OUT/run.log"
    ;;
  eval)
    log "evaluate on the public eval file (seed 42, 256 episodes, DDIM 10)"
    sim python scripts/cp/rollout_lowdim.py --task "eval/${TASK_KEY}_eval.py" --policy_type "lerobot-$POLICY_TYPE" \
      --policy_checkpoint_path "$RUN_ROOT/$JOB/checkpoints/last/pretrained_model" --eval_rounds 256 --num_envs "$NUM_ENVS" \
      --seed 42 $([ "$POLICY_TYPE" = diffusion ] && echo "--ddim_steps 10") --log "$OUT/rollout_public_s42.jsonl" --trace "$OUT/trace_public_s42.npz" --headless \
      --device cuda > "$OUT/eval_public.log" 2>&1
    grep "final success" "$OUT/eval_public.log" | tee -a "$OUT/run.log"
    ;;
  compare)
    load_tools
    log "compare + summarize"
    uv run --no-sync python scripts/store.py compare --store "stores/$NAME" --spec $SPECS \
      --rollout-log "$OUT/rollout_public_s42.jsonl" --format text --json "$OUT/compare.json" > "$OUT/compare.txt" 2>&1 || true
    grep -E "In distribution|success .* in distribution|RESULT" "$OUT/compare.txt" | tee -a "$OUT/run.log"
    uv run --no-sync python scripts/cp/summarize_rollouts.py "$OUT/rollout_public_s42.jsonl" --dataset "$DS" \
      --json "$OUT/summary_public.json" --label "$NAME" > "$OUT/summary_public.txt" 2>&1
    head -3 "$OUT/summary_public.txt" | tail -1 | tee -a "$OUT/run.log"
    if [ "$TASK_KEY" = toy_color_pick ]; then  # which block went into the box: grounding vs manipulation failures
      uv run --no-sync python scripts/cp/colorpick_report.py "$OUT/rollout_public_s42.jsonl" "$OUT/trace_public_s42.npz" \
        --json "$OUT/colorpick_public.json" > "$OUT/colorpick_public.txt" 2>&1 || true
      cat "$OUT/colorpick_public.txt" | tee -a "$OUT/run.log"
    fi
    ;;
  *) echo "unknown stage $stage"; exit 1;;
  esac
done
log "done: $STAGES"
