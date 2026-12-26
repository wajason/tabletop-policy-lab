#!/usr/bin/env bash
# One time per machine: system libraries, the simulator environment (.venv-sim, about 20 GB of downloads),
# a camera test image. Finished steps are skipped, so the script can be run again after a failure.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
T0=$(date +%s)
bash rtx/driver.sh; rc=$?
[ $rc = 10 ] && { log "reboot (sudo reboot), then run the same command again"; exit 10; }
[ $rc = 0 ] || exit 1
log "setup on $(hostname): $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader), $(nproc) CPUs, $(free -g | awk '/Mem/{print $2}') GB RAM, $(df -h . | awk 'NR==2{print $4}') free"
log "1/4 system libraries (scripts/setup_brev_host.sh)"
bash scripts/setup_brev_host.sh > "$OUT/setup_host.log" 2>&1 || log "setup_brev_host.sh reported a problem, see $OUT/setup_host.log"
grep -E "WARNING|needs root|still missing|failed" "$OUT/setup_host.log" | head -5
export PATH="$HOME/.local/bin:$PATH"
# Rendering needs the Vulkan driver of the NVIDIA card. A container only gets it with the "graphics" capability, so check
# this before 20 GB are downloaded.
root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
ICD=$(ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null | head -1)
if [ -z "$ICD" ] && ldconfig -p | grep -q libGLX_nvidia.so.0; then
  ICD=/etc/vulkan/icd.d/nvidia_icd.json
  root mkdir -p "$(dirname "$ICD")" && echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.277"}}' | root tee "$ICD" > /dev/null \
    && log "created $ICD"
fi
command -v vulkaninfo > /dev/null || root apt-get install -y -qq vulkan-tools > "$OUT/vulkan_tools.log" 2>&1
VK=$(VK_ICD_FILENAMES=$ICD vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo" | tr -s ' \t' ' ' | paste -sd ';')
if grep -qi nvidia <<< "$VK"; then log "Vulkan:$VK"
else
  log "Vulkan does not see the NVIDIA GPU, so cameras cannot render here. Driver libraries found: $(ldconfig -p | grep -oE 'libGLX_nvidia.so.0|libnvidia-rtcore.so|libnvoptix.so' | sort -u | paste -sd ' ' || true); NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-not set}; ICD file: ${ICD:-none}. Use an image or instance type with the graphics driver. SKIP_VULKAN_CHECK=1 installs anyway."
  [ "${SKIP_VULKAN_CHECK:-0}" = 1 ] || exit 1
fi
if [ ! -f "$REPO/.venv-sim/.installed" ]; then
  log "2/4 simulator environment (make install-sim), log $OUT/install_sim.log"
  # flash_attn is a 256 MB file that only GitHub serves and that delays all other downloads; GR00T, wall_x and xVLA use it, our policies do not
  grep -v '^flash_attn @' requirements-sim.txt > "$OUT/requirements-sim.txt"
  if SIM_REQUIREMENTS="$OUT/requirements-sim.txt" make install-sim > "$OUT/install_sim.log" 2>&1; then touch "$REPO/.venv-sim/.installed"
  else log "install-sim FAILED:"; tail -15 "$OUT/install_sim.log"; exit 1; fi
fi
log "3/4 imports: $(sim python -c 'import torch, lerobot, isaaclab; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "lerobot", lerobot.__version__)' 2>&1 | tail -1)"
log "4/4 camera test (the first start compiles shaders, a few minutes)"
sim timeout 1500 python scripts/cp/camera_check.py --num_envs 1 --steps 90 --out "$OUT/check" --headless > "$OUT/camera_test.log" 2>&1
if grep -q CAMERA_CHECK "$OUT/camera_test.log"; then
  log "$(grep CAMERA_CHECK "$OUT/camera_test.log")"
  log "setup OK in $(( ($(date +%s) - T0) / 60 )) min; images in $OUT/check"
else
  log "camera test FAILED:"; grep -vi "warning" "$OUT/camera_test.log" | tail -15; exit 1
fi
