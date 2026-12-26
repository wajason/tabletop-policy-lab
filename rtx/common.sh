# Sourced by every rtx/*.sh: paths, logging, the simulator environment.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$REPO/outputs/rtx
mkdir -p "$OUT/live"
export CP_LIVE_DIR=$OUT/live   # newest camera pictures of the running recording
# Some machine images open every shell with a Conda environment for another Isaac Lab. Its paths and variables would mix
# with .venv-sim, so they are dropped here.
if [ -n "${CONDA_PREFIX:-}${CONDA_EXE:-}" ]; then
  PATH=$(tr ':' '\n' <<< "$PATH" | grep -vE '/(ana|mini|mamba)?(conda|forge)[0-9]*/' | paste -sd ':'); export PATH
  unset CONDA_PREFIX CONDA_EXE CONDA_DEFAULT_ENV CONDA_PYTHON_EXE CONDA_SHLVL CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M
fi
export OMNI_KIT_ALLOW_ROOT=1   # containers log in as root
unset PYTHONPATH ISAAC_PATH ISAACSIM_PATH ISAACLAB_PATH CARB_APP_PATH EXP_PATH
export PATH="$HOME/.local/bin:$PATH"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/rtx.log"; }
sim() {  # run a command inside the simulator environment (.venv-sim)
  ( cd "$REPO" && source scripts/sim_env.sh > /dev/null && exec "$@" )
}
kit_of() {  # kit_of <i>: sets KIT, the simulator arguments of process i. Only one Isaac Sim process can use the shader cache;
  # others would compile for minutes at every start, so each gets its own copy.
  KIT=(); [ "$1" = 0 ] && return
  local kr=$REPO/.kit/$1
  [ -d "$kr/cache" ] || { mkdir -p "$kr" && cp -r "$REPO"/.venv-sim/lib/python3.11/site-packages/isaacsim/kit/cache "$kr/"; }
  KIT=(--kit_args "--portable-root $kr")
}
episodes_in() {  # number of episodes of a LeRobot dataset folder (0 if none)
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/meta/info.json'))['total_episodes'])" "$1" 2>/dev/null || echo 0
}
# per task: state machine and its options for recording. disturb: the hand is led off its path (m) and the correction is
# recorded; carry_chain: no pause between lifting and carrying (docs/methods.md).
declare -A SM_OF=([cutlery_arrangement]=v6 [cup_stacking]=v2 [toy_blocks_collection]=v6 [toy_color_pick]=v6 [toy_color_sequence]=v6)
declare -A SM_OPTS_OF=([cutlery_arrangement]=carry_chain=1,disturb=0.03 [toy_blocks_collection]=carry_chain=1,disturb=0.03
                       [toy_color_pick]=carry_chain=1,disturb=0.03,lower_chain=0.05,lower_xy_delta=0.018,release_xy_tol=0.03
                       [toy_color_sequence]=carry_chain=1,disturb=0.03,lower_chain=0.05,lower_xy_delta=0.018,release_xy_tol=0.03)
declare -A TASK_ID=([cup_stacking]=HCIS-CupStacking-SingleArm-v0 [cutlery_arrangement]=HCIS-CutleryArrangement-SingleArm-v0
                    [toy_blocks_collection]=HCIS-ToyBlocksCollection-SingleArm-v0 [toy_color_pick]=HCIS-ToyColorPick-SingleArm-v0
                    [toy_color_sequence]=HCIS-ToyColorSequence-SingleArm-v0)
