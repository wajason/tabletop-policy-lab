# On a rented or an own server

[中文](servers.zh-TW.md)

| What you want to do | Machine |
|---|---|
| Recompute all results: `uv run reproduce.py` | Any computer |
| Repeat evaluations, record demonstrations | Linux with an RT-core NVIDIA GPU (tested on RTX 6000 Ada and L40S), driver 570 or 580. A100/H100 cannot render cameras |
| Only train on recorded data | Any NVIDIA GPU, an A100 as well |

## Rented GPU

1. Rent a **virtual machine** with Ubuntu 24.04 and an **NVIDIA RTX 6000 Ada** (or L40S), preferably an Isaac Sim VM image with NVIDIA driver 580 pre-installed. Avoid containers, whose host driver cannot be changed.
2. Log in with SSH and run:

   ```bash
   sudo apt update && sudo apt install -y git gh ffmpeg tmux
   curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
   git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
   bash rtx/replace_driver.sh                      # skipped automatically if driver is already 570 or 580
   bash rtx/run.sh setup                           # simulator (~20 GB), ends with a camera rendering check
   ```
3. Download the final checkpoints from Hugging Face (or copy `checkpoints.zip` to the repo root):
   ```bash
   hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
   hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence
   ```
4. Start inside `tmux` so disconnects do not interrupt runs: `tmux new -s run`, then `uv run reproduce.py eval` (or `compare`).
5. Copy `outputs/rtx/` back before releasing the machine: `scp -P <port> -r <user>@<host>:tabletop-policy-lab/outputs/rtx .`

Do not reboot the machine after the driver was replaced. Everything on it is lost when it is released.

## Own server

Check with `nvidia-smi` that the card has RT cores and the driver is 570 or 580, then start with the `curl` line above and leave out
`replace_driver.sh`. `setup` installs a few system libraries and needs `sudo` for them.

## If something fails

| Message or behavior | Cause and solution |
|---|---|
| `Vulkan does not see the NVIDIA GPU` | The card or the container has no graphics support: use a virtual machine with an L40S or an RTX card |
| The simulator crashes at the start of the renderer | Driver 590 or newer: use 570 or 580 |
| Out of GPU memory | One simulator needs about 8 GB. Close other programs, or set `NUM_ENVS=8` for a single evaluation |
| The connection was lost | Run the same command again; finished steps are skipped |
