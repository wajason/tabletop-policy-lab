#!/usr/bin/env bash
# NVIDIA driver with Vulkan: installs driver 580 on a plain Ubuntu 24.04 virtual machine, or adds the missing graphics
# libraries in a container. Does nothing if a driver >= 570 with its graphics
# libraries is already there. Called by setup.sh. Exit code: 0 ready, 10 installed but a reboot is needed, 1 failed.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
ready() {
  local v; v=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  [ "${v%%.*}" -ge 570 ] 2>/dev/null && [ "${v%%.*}" -lt 590 ] && grep -q libGLX_nvidia.so.0 <<< "$(ldconfig -p)"
}
ready && exit 0
# A driver that is already there is never replaced. Isaac Sim 5.1 needs the 570 or 580 branch; newer ones crash in
# rtx.scenedb (isaac-sim/IsaacSim issue 912).
HAVE=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
if [ -n "$HAVE" ] && { [ "${HAVE%%.*}" -lt 570 ] || [ "${HAVE%%.*}" -ge 590 ]; }; then
  log "this machine has driver $HAVE, but Isaac Sim 5.1 needs the 570 or 580 branch; on a rented virtual machine run: bash rtx/replace_driver.sh"; exit 1
fi
in_container() { [ -f /.dockerenv ] || [ -f /run/.containerenv ] || { command -v systemd-detect-virt > /dev/null && systemd-detect-virt -cq; } || [ ! -d /run/systemd/system ]; }
# A container shares the driver of its host and often gets only its compute libraries. The graphics libraries are ordinary
# files: take the missing ones from NVIDIA's installer of exactly the same version (no kernel module, nothing overwritten).
if in_container; then
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  [ -n "$V" ] || { log "container without a visible NVIDIA GPU"; exit 1; }
  root true 2>/dev/null || { log "adding the graphics libraries needs root"; exit 1; }
  D=${DRIVER_TMP:-/tmp}/nvidia-$V; LIB=${DRIVER_LIB:-/usr/lib/x86_64-linux-gnu}; SHARE=${DRIVER_SHARE:-/usr/share}
  log "container, host driver $V: adding the missing graphics libraries"
  mkdir -p "$D"; ok=0
  command -v curl > /dev/null || root apt-get install -y -qq curl > /dev/null 2>&1
  for u in XFree86/Linux-x86_64 tesla; do
    curl -fsSL --retry 3 -o "$D/driver.run" "https://us.download.nvidia.com/$u/$V/NVIDIA-Linux-x86_64-$V.run" && { ok=1; break; }
  done
  [ $ok = 1 ] || { log "NVIDIA has no installer for $V"; exit 1; }
  rm -rf "$D/x"; sh "$D/driver.run" -x --target "$D/x" > "$OUT/driver.log" 2>&1 || { log "unpacking the installer FAILED, see $OUT/driver.log"; exit 1; }
  n=0
  for f in "$D"/x/*.so."$V"; do b=$(basename "$f"); [ -e "$LIB/$b" ] || { root cp "$f" "$LIB/$b"; n=$((n+1)); }; done
  root mkdir -p "$SHARE/vulkan/icd.d" "$SHARE/glvnd/egl_vendor.d" "$SHARE/nvidia"
  for x in "nvidia_icd.json vulkan/icd.d" "10_nvidia.json glvnd/egl_vendor.d" "nvoptix.bin nvidia"; do set -- $x
    [ -e "$SHARE/$2/$1" ] || [ ! -e "$D/x/$1" ] || root cp "$D/x/$1" "$SHARE/$2/$1"; done
  root ldconfig ${DRIVER_LIB:+-n "$DRIVER_LIB"}; rm -rf "$D"
  log "added $n libraries"
  [ -n "${DRIVER_LIB:-}" ] && exit 0
  ready && exit 0; log "the graphics libraries are still not found"; exit 1
fi
# On a person's own computer the driver is their decision, so it is only installed when asked for.
[ "${INSTALL_DRIVER:-0}" = 1 ] || { log "no NVIDIA graphics driver found. Install version 570 or 580 yourself, or on an empty virtual machine run: INSTALL_DRIVER=1 bash rtx/run.sh setup"; exit 1; }
root true 2>/dev/null || { log "installing the driver needs root or sudo without a password"; exit 1; }
[ -f "$OUT/driver_installed" ] && { log "the driver is installed but not active; reboot the machine"; exit 10; }
K=$(uname -r); L="$OUT/driver.log"
log "no graphics driver on kernel $K: installing NVIDIA 580 (log $L)"
APT=(env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -o DPkg::Lock::Timeout=900 -y -qq)
has() { [ -n "$(apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ && $2 != "(none)"')" ]; }
root "${APT[@]}" update > "$L" 2>&1
# a ready-made (signed) module for the running kernel if Ubuntu has one, else build it, else the current kernel with its module
if has "linux-modules-nvidia-580-server-open-$K"; then P=("linux-modules-nvidia-580-server-open-$K" "linux-modules-extra-$K"); HOW="ready-made module"
elif has "linux-headers-$K"; then P=("linux-headers-$K" nvidia-dkms-580-server-open); HOW="module built here"
else P=(linux-image-generic linux-modules-nvidia-580-server-open-generic); HOW="new kernel"; fi
log "kernel module: $HOW"
root "${APT[@]}" install --no-install-recommends "${P[@]}" libnvidia-gl-580-server nvidia-utils-580-server libnvidia-compute-580-server \
  libnvidia-decode-580-server libnvidia-encode-580-server libvulkan1 vulkan-tools libegl1 >> "$L" 2>&1 \
  || { log "driver installation FAILED:"; tail -8 "$L"; exit 1; }
touch "$OUT/driver_installed"
root modprobe -r nouveau >> "$L" 2>&1; root modprobe nvidia >> "$L" 2>&1; root modprobe nvidia_uvm >> "$L" 2>&1; root modprobe nvidia_drm >> "$L" 2>&1
if ready; then log "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader) active without a reboot"; exit 0; fi
log "driver installed; the machine has to be rebooted once"; exit 10
