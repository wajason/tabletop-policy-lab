# Sourced by the scripts in experiments/: the repository's folder, this machine's tools and the simulator environment.
# Everything works from any folder. A machine that needs more (ffmpeg libraries that are not installed system-wide, a shared
# GPU) can place env.sh, simrun.sh and gpu_gate.sh next to the repository; they are used when they exist.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MACHINE=$(dirname "$REPO")
load_tools() { if [ -f "$MACHINE/env.sh" ]; then source "$MACHINE/env.sh"; fi; }
sim() {  # run a command in the simulator environment (.venv-sim)
  if [ -x "$MACHINE/simrun.sh" ]; then "$MACHINE/simrun.sh" "$@"
  else ( cd "$REPO" && source scripts/sim_env.sh > /dev/null && export HF_USER="${HF_USER:-local}" && exec "$@" ); fi
}
gpu_gate() {  # gpu_gate <MiB> <job>: on a shared GPU, wait until there is room
  if [ -x "$MACHINE/gpu_gate.sh" ]; then "$MACHINE/gpu_gate.sh" "$@"; fi
}
