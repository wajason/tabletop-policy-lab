#!/usr/bin/env bash
# Replaces the NVIDIA driver of a rented Ubuntu 24.04 virtual machine by version 580.126.09, without a reboot. Needed when the machine comes
# with another version (Isaac Sim 5.1 works with 570 and 580). Only for a machine of your own: other programs must not use the GPU.
# Do not reboot the machine afterwards; the driver belongs to the kernel that is running now.
#
# Usage: bash rtx/replace_driver.sh
set -uo pipefail
V=580.126.09; D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
have() { nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1; }
v=$(have); if [ "${v%%.*}" = 570 ] || [ "${v%%.*}" = 580 ]; then echo "driver $v is fine, nothing to do"; exit 0; fi
[ -f /.dockerenv ] || [ -f /run/.containerenv ] || systemd-detect-virt -cq && { echo "this is a container: it uses the driver of its host, which cannot be replaced from here"; exit 1; }
sudo true || { echo "this needs sudo"; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "a program is using the GPU; stop it first"; exit 1; }
sudo systemctl disable --now apt-daily.timer apt-daily-upgrade.timer > /dev/null 2>&1   # an automatic update would install a kernel without this driver
A="sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -o DPkg::Lock::Timeout=600"
$A update -qq && $A install -y -qq build-essential "linux-headers-$(uname -r)" libvulkan1 vulkan-tools libegl1 curl > /dev/null || { echo "installing the packages failed"; exit 1; }
curl -fL --retry 3 -o "$D/driver.run" "https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run" && sh "$D/driver.run" --check > /dev/null || { echo "the download failed"; exit 1; }
sudo systemctl stop nvidia-persistenced 2>/dev/null
for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia nouveau; do grep -q "^$m " /proc/modules && sudo modprobe -r $m; done
printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo tee /etc/modprobe.d/blacklist-nouveau.conf > /dev/null
sudo sh "$D/driver.run" --silent --no-questions --ui=none --no-x-check --no-nouveau-check --kernel-module-type=proprietary --tmpdir="$D" || { echo "the installer failed, see /var/log/nvidia-installer.log"; exit 1; }
sudo modprobe nvidia && sudo modprobe nvidia_uvm && sudo modprobe nvidia_drm; sudo nvidia-modprobe -c0 -u -m
[ "$(have)" = $V ] && echo "driver $V is active. Do not reboot this machine." || { echo "the driver is not active"; exit 1; }
