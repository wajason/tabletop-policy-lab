#!/usr/bin/env bash
# From the recorded parts of rtx/record.sh to a checked training set: merge, audit, coverage, figures.
#
# Usage: experiments/image/prepare.sh <task_key> <name>
#   task_key  cutlery_arrangement | toy_color_pick | toy_color_sequence
#   name      the parts are datasets/local/<name>_pNN with a .complete file; the result is datasets/local/<name>.
#             It is merged again when parts were added. The parts are kept (KEEP_PARTS=0 removes them once the merged
#             dataset holds all of their episodes).
#   SPEC_DIR  folder with the requirements (default my_specs/<task_key>; second cutlery round: my_specs/cutlery_arrangement_round2)
# Writes outputs/image/<name>/{audit,ingest,verify}.txt and verify.json; coverage figures in stores/<name>/figures/.
set -euo pipefail
TASK_KEY=$1; NAME=$2
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
cd "$REPO"
load_tools
DS=datasets/local/$NAME; OUT=outputs/image/$NAME; mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
episodes() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/meta/info.json'))['total_episodes'])" "$1" 2>/dev/null || echo 0; }

PARTS=(); TOTAL=0
for p in "$DS"_p[0-9][0-9]; do
  [ -f "$p/.complete" ] || { [ -d "$p" ] && log "skipped (not complete): $p"; continue; }
  PARTS+=("$(basename "$p")"); TOTAL=$((TOTAL + $(episodes "$p")))
done
if [ ${#PARTS[@]} -gt 0 ] && [ "$(episodes "$DS")" != "$TOTAL" ]; then
  log "merge ${#PARTS[@]} parts, $TOTAL episodes"
  rm -rf "$DS"
  if [ ${#PARTS[@]} = 1 ]; then cp -r "datasets/local/${PARTS[0]}" "$DS" && rm "$DS/.complete"
  else uv run --no-sync python scripts/cp/merge_lowdim.py "$NAME" "${PARTS[@]}" 2>&1 | tail -1 | tee -a "$OUT/run.log"; fi
fi
N=$(episodes "$DS")
[ "$N" -gt 0 ] || { log "no episodes in $DS"; exit 1; }
if [ "${KEEP_PARTS:-1}" = 0 ] && [ "$N" = "$TOTAL" ]; then for p in "${PARTS[@]}"; do rm -rf "datasets/local/$p"; done; log "removed ${#PARTS[@]} merged parts"; fi

log "audit + ingest + verify ($N episodes)"
uv run --no-sync python scripts/cp/audit_demos.py --dataset "$DS" --json "$OUT/audit.json" > "$OUT/audit.txt" 2>&1 || log "audit reported a problem, see $OUT/audit.txt"
rm -rf "stores/$NAME"
uv run --no-sync python scripts/store.py ingest --dataset "$DS" > "$OUT/ingest.txt" 2>&1
uv run --no-sync python scripts/store.py verify --store "stores/$NAME" --spec "${SPEC_DIR:-my_specs/$TASK_KEY}"/*.ttl --format text --json "$OUT/verify.json" > "$OUT/verify.txt" 2>&1 || true
grep -E "RESULT|covered|references seen" "$OUT/verify.txt" | tee -a "$OUT/run.log"
tail -2 "$OUT/audit.txt" | tee -a "$OUT/run.log"
log "done: $DS, $N episodes, $(du -sh "$DS" | cut -f1); figures in stores/$NAME/figures/"
