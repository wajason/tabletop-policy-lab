# Camera part: recording and evaluation

These steps render camera images, so they need a GPU with RT cores (RTX card or L40S). `reproduce.py` in the main folder calls them; use them
directly only for other settings. Everything can be run again after an interruption.

```bash
bash rtx/run.sh setup       # once: system libraries, simulator (about 20 GB), camera test
bash rtx/run.sh status      # results so far
```

| Command | Output |
|---|---|
| `bash rtx/run.sh record <task> <name> <episodes>` | dataset with the task's demonstrator, in parts of 50 episodes: `datasets/local/<name>_pNN` |
| `bash rtx/run.sh record_parallel <task> <name> <episodes> [processes] [environments each]` | the same with several processes side by side (8 GB each) |
| `bash rtx/run.sh eval <task> <policy folder> <tag> [seed] [episodes]` | `scripts/rollout.py` with read-only traces: `outputs/rtx/eval/<tag>/` |

- `<task>` is `cutlery_arrangement`, `cutlery_arrangement_beyond` (areas 3 cm wider), `toy_color_sequence` or `toy_color_pick`.
- Every counted episode has its own start state, drawn from the seed and its number, so two policies can be compared in pairs.
- After recording, `experiments/image/prepare.sh <task> <name>` merges the parts and checks the coverage, and
  `experiments/image/train.sh <name> <job>` trains a policy.
- Isaac Sim 5.1 needs NVIDIA driver 570 or 580. Version 590 and newer crash when the renderer starts.
- On an empty virtual machine without a driver, `INSTALL_DRIVER=1 bash rtx/run.sh setup` installs driver 580 as well.
- On a rented virtual machine with another driver version, `bash rtx/replace_driver.sh` replaces it by version 580.
- Step by step on a rented or an own server: [`docs/servers.md`](../docs/servers.md).
