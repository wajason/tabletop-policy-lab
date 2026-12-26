#!/usr/bin/env bash
# Train an image policy (rollout contract: front + wrist camera 480x640, joint state) on the general environment.
#
# Usage: experiments/image/train.sh <dataset_name> <job_name> [lerobot-train flag ...]
#   dataset_name  folder under datasets/local/ (repo id local/<dataset_name>)
#   job_name      output folder outputs/train/<job_name> (removed first unless RESUME=1)
# Environment:
#   POLICY      diffusion (default) | act | smolvla (fine-tunes checkpoints/smolvla_base_franka, made by scripts/cp/smolvla_base.py;
#               it reads the task text itself)
#   RECIPE      ours (default) | lerobot: LeRobot's own settings of the model and no averaged weights; used for SmolVLA
#   TRAINER     ema (default): scripts/cp/train_ema.py --in_memory --compile; stores averaged and raw weights, reads the
#               frames from shared memory (scripts/cp/frame_cache.py; the cache stays in /dev/shm until it is removed)
#               lerobot: the unchanged lerobot-train
#   AMP         bf16 (default) | no: mixed precision of the training
#   OBS, HORIZON, NAS   diffusion: observation steps (default 1: the cameras refresh at 30 Hz, so two consecutive
#               60 Hz frames are often the same image), predicted steps (16), executed steps per inference (8)
#   AUX         weight of the auxiliary object-position loss (TRAINER=ema; default 0 = off; scripts/cp/aux_position.py)
#   JITTER      random light on the training images, relative strength (TRAINER=ema; default 0 = off)
#   (instruction) a dataset made by scripts/cp/add_text_embedding.py trains a policy that also reads the task text; the
#               embeddings of all texts are stored with the checkpoint for scripts/cp/rollout_traced.py
#   CHUNK       ACT: predicted steps (default 100); NAS then defaults to CHUNK
#   ENC_PARTS   run the image encoders on this many images at a time and recompute them in the backward pass (TRAINER=ema;
#               default 0 = off): same result with less GPU memory; ENC_PARTS=16 trains the diffusion policy in 4.4 GB
#   KEEP_LAST   1: the last camera's encoder is not recomputed; with ENC_PARTS=32 faster than ENC_PARTS=16, in 6 GB
#   PARTS       process each batch in parts of this many samples and add up the gradients (TRAINER=ema; default 0 = off):
#               same batch size and steps with less GPU memory, for networks whose other layers are large (ACT)
#   GPU_MB      upper limit for the memory PyTorch may reserve, in MiB (TRAINER=ema; default 0 = no limit)
#   STEPS       training steps (default 60000); SAVE_FREQ (default 20000); BATCH (default 32); SEED (default 1000)
#   RESUME=1    continue an interrupted run from checkpoints/last
#   RUN_ROOT, LOG_ROOT   folders for checkpoints and logs (default outputs/train and outputs/image), for a full disk
#   KEEP_CKPTS  checkpoint steps to keep (all others older than the last are deleted while training, and the Adam
#               state of the final checkpoint after it; scripts/cp/prune_ckpts.py)
#
# Diffusion settings (fixed before any image result):
#   crop_shape 432x576 (90% of the image; random crop in training, centre crop at rollout). No resize_shape: the
#   official rollout strips resize_shape/crop_ratio from the checkpoint config, so a resize would not be applied
#   at rollout. One image encoder per camera. The sampler is part of the checkpoint: DDIM with 10
#   steps (the noise schedule used in training is the same); with LeRobot's default the official rollout would run
#   100 network passes per inference. n_action_steps (NAS) is also read from the checkpoint at rollout.
# ACT settings: chunk_size and n_action_steps 100 as in the original training guide.
set -euo pipefail
DS_NAME=$1; JOB=$2; shift 2
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
cd "$REPO"
load_tools
POLICY=${POLICY:-diffusion}; STEPS=${STEPS:-60000}; SAVE_FREQ=${SAVE_FREQ:-20000}; BATCH=${BATCH:-32}; SEED=${SEED:-1000}
RESUME=${RESUME:-0}; KEEP_CKPTS=${KEEP_CKPTS:-}; TRAINER=${TRAINER:-ema}; AUX=${AUX:-0}
RECIPE=${RECIPE:-ours}; [ "$RECIPE" = ours ] || [ "$RECIPE" = lerobot ] || { echo "unknown RECIPE $RECIPE"; exit 1; }
OBS=${OBS:-1}; HORIZON=${HORIZON:-16}
if [ "$POLICY" = act ]; then CHUNK=${CHUNK:-100}; NAS=${NAS:-$CHUNK}; elif [ "$POLICY" = smolvla ]; then CHUNK=${CHUNK:-50}; NAS=${NAS:-25}; else NAS=${NAS:-8}; fi
export ACCELERATE_MIXED_PRECISION=${AMP:-bf16}
TRAIN_CMD="lerobot-train"
if [ "$TRAINER" = ema ]; then
  TRAIN_CMD="python scripts/cp/train_ema.py --in_memory --compile"
  # the pretrained policies are fine-tuned as their authors do, without weight averaging
  case $POLICY-$RECIPE in smolvla-*|*-lerobot) TRAIN_CMD="$TRAIN_CMD --no_ema";; esac
  if [ "$AUX" != 0 ]; then TRAIN_CMD="$TRAIN_CMD --aux_position=$AUX"; fi
  if [ "${JITTER:-0}" != 0 ]; then TRAIN_CMD="$TRAIN_CMD --jitter=$JITTER"; fi
  if [ "${ENC_PARTS:-0}" != 0 ]; then TRAIN_CMD="$TRAIN_CMD --encoder_parts=$ENC_PARTS"; fi
  if [ "${KEEP_LAST:-0}" = 1 ]; then TRAIN_CMD="$TRAIN_CMD --keep_last_encoder"; fi
  if [ "${PARTS:-0}" != 0 ]; then TRAIN_CMD="$TRAIN_CMD --micro_batch=$PARTS"; fi
  if [ "${GPU_MB:-0}" != 0 ]; then TRAIN_CMD="$TRAIN_CMD --gpu_mb=$GPU_MB"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; fi
fi
RUN=${RUN_ROOT:-outputs/train}/$JOB; LOGDIR=${LOG_ROOT:-outputs/image}/$JOB
mkdir -p "$LOGDIR"
case $POLICY in
  diffusion) PFLAGS=(--policy.type=diffusion --policy.crop_shape="[432,576]" --policy.crop_is_random=true
                     --policy.use_separate_rgb_encoder_per_camera=true --policy.n_obs_steps="$OBS" --policy.horizon="$HORIZON"
                     --policy.n_action_steps="$NAS" --policy.drop_n_last_frames=$((HORIZON - NAS - OBS + 1))
                     --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10);;
  act) PFLAGS=(--policy.type=act --policy.chunk_size="$CHUNK" --policy.n_action_steps="$NAS");;
  smolvla) [ -f checkpoints/smolvla_base_franka/config.json ] || uv run --no-sync python scripts/cp/smolvla_base.py
           PFLAGS=(--policy.path=checkpoints/smolvla_base_franka --policy.chunk_size="$CHUNK" --policy.n_action_steps="$NAS"
                   --policy.freeze_vision_encoder=false --policy.train_expert_only=false)
           TRAIN_CMD=${TRAIN_CMD/ --compile/};;
  *) echo "unknown POLICY $POLICY"; exit 1;;
esac
if [ "$RECIPE" = lerobot ]; then
  case $POLICY in
    diffusion) PFLAGS=(--policy.type=diffusion);;
    act) PFLAGS=(--policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100);;
    smolvla) PFLAGS=(--policy.path=checkpoints/smolvla_base_franka);;
  esac
fi
# on a shared GPU: wait until there is room (a local script, not part of the repository)
gpu_gate "${GPU_NEED:-12000}" "$JOB"
if [ "$RESUME" = 1 ] && [ -f "$RUN/checkpoints/last/training_state/optimizer_state.safetensors" ]; then
  echo "[$(date +%H:%M:%S)] resume $JOB" | tee -a "$LOGDIR/run.log"
  TLOG=$LOGDIR/train_resume.log
  uv run --no-sync $TRAIN_CMD --config_path="$RUN/checkpoints/last/pretrained_model/train_config.json" --resume=true --output_dir="$RUN" >> "$TLOG" 2>&1 &
else
  rm -rf "$RUN" "$LOGDIR/train_resume.log"
  echo "[$(date +%H:%M:%S)] train $JOB: $POLICY on $DS_NAME, $STEPS steps, batch $BATCH, seed $SEED, recipe $RECIPE, ${PFLAGS[*]}, aux $AUX, jitter ${JITTER:-0}, encoder parts ${ENC_PARTS:-0} (keep last ${KEEP_LAST:-0}), batch parts ${PARTS:-0}, $TRAINER, $ACCELERATE_MIXED_PRECISION, sketch ${SKETCH:-0}, extra: $*" | tee -a "$LOGDIR/run.log"
  TLOG=$LOGDIR/train.log
  uv run --no-sync $TRAIN_CMD --dataset.repo_id="local/$DS_NAME" --dataset.root="datasets/local/$DS_NAME" \
    "${PFLAGS[@]}" --policy.device=cuda --policy.push_to_hub=false --output_dir="$RUN" --job_name="$JOB" \
    --wandb.enable=false --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=200 --num_workers=12 \
    --seed="$SEED" "$@" > "$TLOG" 2>&1 &
fi
TP=$!
( while kill -0 $TP 2>/dev/null; do sleep 120; uv run --no-sync python scripts/cp/prune_ckpts.py "$RUN" --keep $KEEP_CKPTS > /dev/null 2>&1 || true; done ) &
wait $TP
uv run --no-sync python scripts/cp/prune_ckpts.py "$RUN" --final --keep $KEEP_CKPTS | tee -a "$LOGDIR/run.log"
[ -f "datasets/local/$DS_NAME/meta/text_embedding.npz" ] && cp "datasets/local/$DS_NAME/meta/text_embedding.npz" "$RUN/checkpoints/last/pretrained_model/"
LOGS=("$LOGDIR/train.log"); [ -f "$LOGDIR/train_resume.log" ] && LOGS+=("$LOGDIR/train_resume.log")
cat "${LOGS[@]}" > "$LOGDIR/train_full.log"
uv run --no-sync python scripts/cp/parse_train_log.py "$LOGDIR/train_full.log" --labels "$JOB" --csv-dir "$LOGDIR" | tee -a "$LOGDIR/run.log"
echo "[$(date +%H:%M:%S)] done $JOB" | tee -a "$LOGDIR/run.log"
