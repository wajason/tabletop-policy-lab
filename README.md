<div align="center">

# Tabletop Policy Lab

**Evaluation-Driven Visuomotor Imitation Learning, Compositional Coverage Auditing & Cross-GPU Reproducible Benchmarks in Isaac Sim**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LeRobot 0.4.4](https://img.shields.io/badge/LeRobot-0.4.4-FF9D00)](https://github.com/huggingface/lerobot)
[![Isaac Lab](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%20%2F%20Lab-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Tests](https://img.shields.io/badge/tests-247%20passed-2EA44F)](tests/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-2%20Checkpoints-FFD21E)](https://huggingface.co/wajason)
[![HF Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-2%20LeRobot%20v3-FFD21E)](https://huggingface.co/datasets/wajason/tabletop-cutlery-img)

[繁體中文](README.zh-TW.md) · [Quickstart](#quickstart--reproduction) · [Benchmarks](#headline-benchmarks--cross-gpu-reproduction) · [Failure Autopsy](#failure-mode-autopsy-real-camera-evidence) · [Reusable Toolkit](#reusable-engineering-toolkit) · [Hugging Face Hub](#pretrained-checkpoints--datasets)

</div>

> **Why does a 100%-reliable scripted demonstrator train a 41% visuomotor policy?**
> **Tabletop Policy Lab** is a fully reproducible visuomotor manipulation benchmark and diagnostic toolkit for a 7-DoF Franka arm in NVIDIA Isaac Sim. Every final policy observes **only** two RGB cameras (front + wrist), 9 joint positions, and a language instruction—never ground-truth object poses. Beyond final checkpoints, this repository provides the complete evaluation-feedback loop: OWL/SHACL compositional coverage verification, auxiliary spatial localization heads, clause-split language grounding, stage-level trace auditing, and paired cross-GPU reproducibility tests.

<p align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/media/cutlery_demo.gif" alt="Cutlery Arrangement 2x2 Randomized Demos" width="100%"><br>
        <b>Cutlery Arrangement — 4 Randomized Poses & Lighting</b><br>
        <code>243/256 (94.9%)</code> · Cross-GPU RTX 4090: <code>249/256 (97.3%)</code>
      </td>
      <td align="center" width="50%">
        <img src="docs/media/sequence_demo.gif" alt="Ordered Two-Block 2x2 Multi-Order Demos" width="100%"><br>
        <b>Ordered Two-Block — 4 Distinct Orders & Wordings</b><br>
        <code>239/256 (93.4%)</code> · <b>0/512</b> wrong-order errors across GPUs
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/same_scene_3way.gif" alt="Identical Scene, 3 Different Language Instructions" width="94%"><br>
        <b>Language Grounding Proof — Identical Start Scene & Lighting, Only the Text Changes</b><br>
        Same pixel-0 block positions across all 3 runs; text alone directs the arm to green, blue, or triangle (<code>256/256 = 100.0%</code> strict release-and-rest)
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/3models_compare.gif" alt="3-Model Same-Start Comparison" width="90%"><br>
        <b>Same-Start 3-Architecture Showdown (Ordered Task, validation seed 7)</b><br>
        Diffusion Policy (<code>64/64 = 100.0%</code>) vs. ACT (<code>43/64 = 67.2%</code>) vs. SmolVLA (<code>37/64 = 57.8%</code>)
      </td>
    </tr>
  </table>
</p>

---

## Closed-Loop Engineering Architecture

Most imitation-learning pipelines treat demonstration recording as a one-shot step. Here, every refinement is driven by paired statistical tests and per-episode stage traces:

```mermaid
flowchart LR
    A["Markovian Demonstrator<br/>(Position-only + DART pushes)"] --> B["OWL/SHACL Coverage Audit<br/>(Poses · Light · Object Relation · Task Target)"]
    B --> C["Policy Training<br/>(Dual ResNet-18 + Aux Spatial Loss<br/>+ Clause-Split MiniLM Embeddings)"]
    C --> D["GPU-Batched Rollout<br/>(Unmodified rollout.py Wrapper<br/>+ Full 60 Hz Trace Logging)"]
    D --> E["Stage & Paired Audit<br/>(Exact McNemar · Wilson CI<br/>+ Cross-GPU Verification)"]
    E -. "Root-Cause Feedback" .-> A
```

---

## Headline Benchmarks & Cross-GPU Reproduction

All headline evaluations run once on **256 unseen public seed-42 starts** in native cloud environments (A100 training; RTX 6000 Ada / L40S native rendering & evaluation), then independently repeat on a separate **NVIDIA RTX 4090 (24 GB, driver 575) inside an Isaac Sim Docker container** using identical public evaluation files (start positions matched within $2\times 10^{-6}\,\text{m}$):

| Task & Policy (`HF rev.`) | Native Cloud Run (RTX 6000 Ada / L40S) | Independent Docker Repeat (RTX 4090 24 GB) | Pooled (512 eps) | Exact McNemar $p$ | Key Reliability Metric |
|---|---|---|---|---|---|
| **Cutlery Arrangement** (`1701685`) | **243/256** (94.9%, [91.5, 97.0]) | **249/256** (97.3%, [94.5, 98.7]) | **492/512 (96.1%)** | `0.18` | Only 3/13 failures repeat across GPUs |
| **Ordered Two-Block** (`b6a3f15`) | **239/256** (93.4%, [89.6, 95.8]) | **238/256** (93.0%, [89.2, 95.5]) | **477/512 (93.2%)** | `1.00` | **0/512** wrong order · **512/512** first block right |
| **Out-of-Coverage Stress Test** ($\pm 7$ cm) | **53/64** (82.8%, [71.8, 90.1]) | — (validation seed 7, 2 cm beyond training) | — | — | **0/64** wrong order · **64/64** first block right |

**Multi-hardware compute parity:** Physics-only low-dim ablations & Diffusion Policy training ran on **NVIDIA A100**; camera recording, multi-model training & primary evaluations ran natively on **NVIDIA RTX 6000 Ada / L40S**; independent reproducibility verification ran inside **Docker on NVIDIA RTX 4090 (24 GB, driver 575)** with statistically indistinguishable performance ($p = 0.18$ and $p = 1.00$).

### Three Architectures on Identical Demonstrations & Starts

Evaluated on **64 common validation starts (seed 7)** per task (batch size 32; 16-env inference latency measured on A100):

| Architecture | Vision Backbone | Action Horizon (Pred / Exec) | Inference (16 envs) | Cutlery (seed 7) | Ordered Sequence (seed 7) | Training Steps (Cutlery / Ordered) |
|---|---|---|---:|---:|---:|---:|
| **Diffusion Policy** (final) | Dual ResNet-18 + Spatial Softmax + Aux Head | 16 / 8 | `569.1 ms` | **61/64 (95.3%)** | **64/64 (100.0%)** | 60,000 / 60,000 |
| **ACT** | ResNet-18 (ImageNet) + Aux Head | 100 / 25 | `475.6 ms` | 52/64 (81.3%) | 43/64 (67.2%) | 7,500 / 30,000 |
| **SmolVLA** | Pretrained SmolVLM2 (450M, frozen VLM) | 50 / 50 | `1778.8 ms` | 39/64 (60.9%) | 37/64 (57.8%) | 2,500 / 10,000 |

> **Engineering Takeaway (CNN vs. VLA):** General-purpose VLMs excel at open-vocabulary semantics, but millimeter-scale closed-loop tabletop manipulation is governed by **spatial localization precision** (`0.12–0.19 cm` wrist error via auxiliary heads) and **control latency** (`3.1×` faster than SmolVLA). Training budgets differed across checkpoints, so this benchmark characterizes our trained models and their accuracy–latency trade-off rather than ranking model families under equal compute.

---

## Failure-Mode Autopsy (Real Camera Evidence)

Paired cross-GPU repeats reveal that most single-run failures do not repeat (`3/13` cutlery, `7/17` ordered). Auditing the **repeating structural failures** pinpoints the exact physical cause behind both remaining bottlenecks:

<p align="center">
  <img src="docs/media/repro_failures.jpg" alt="Real camera evidence of both repeatable failure mechanisms" width="96%">
</p>

1. **Cutlery Close Starts (`8–10 cm` apart: `43/54 = 79.6%` vs. `>12 cm`: `375/382 = 98.2%`):**
   When the adjacent knife lies within **6.5 cm** across the hand (`5.5 cm` open-finger reach + `1.0 cm` knife half-width), the open far finger lands directly on top of the knife handle, holding the gripper **~9.5 mm too high** above the fork (`2/9 = 22.2%` lifts vs. `43/45 = 95.6%` otherwise). Because collision-free demonstrators avoid closing over the knife, adding more close-pair demos still provides zero recovery examples from that state (`p = 0.473`)—explaining why the gripper stays closed in `6/7` missed close starts.
2. **Ordered Sequence (`red triangle → green bridge`: `26/40 = 65.0%` & `27/40 = 67.5%` vs. other 5 orders `≥ 97.7%`, Fisher $p \le 2.5\times10^{-8}$):**
   Scene layout places the box `(3.00, 0.80)`, blue cylinder `(3.33, 0.82)`, and green bridge `(3.45, 0.82)` collinearly. **Only in `red → green`** does the blue cylinder sit directly along the return path in all 40 episodes (`blue → green` reaches `55/56 = 98.2%` once the cylinder is removed!). As the wrist camera passes over the blue cylinder, failed runs stop early in the empty gap between blocks (`11/14` original, $p=1.6\times10^{-7}$; `7/11` repeat, $p=2.6\times10^{-5}$; `0/53` successes).

---

## Key Empirical Findings

1. **Demonstrator observability beats demonstrator success rate:** A 100%-reliable velocity-braking demonstrator (`v5`) yielded only **41.0%** policy success because visuomotor policies observe positions, not velocity. Switching to position-only Markovian descent rules, removing hover pauses, and injecting DART recovery pushes lifted the exact same architecture from `43/256` (course baseline) to `255/256` (low-dim) and `243/256` (dual-camera).
2. **Clause-split unit-norm text embeddings fix order collapse without changing LeRobot:** Whole-sentence embeddings collapse opposite orders (min cosine distance `0.076`), while $\sqrt{384}$-scaled embeddings drown spatial state (`193/256` vs. `253/256`). Splitting at `", then"` lifts order separation to `0.591`, delivering **0/512 wrong-order errors** across both GPUs.
3. **Marginal coverage hides fatal compositional gaps:** Datasets passing **100% of marginal coverage axes** still dropped from **91.8% to 53.9%** ($p = 3.7\times10^{-22}$) under joint target–location gaps—directly exposed by extending the OWL/SHACL ontology with `Task Target` and `Object Relation`.
4. **Cross-GPU repeats separate noise from true failure modes:** Single-run rollouts capture failure *types*, whereas paired repeats across GPU architectures isolate truly structural hard starts; statistical tests are always computed per run to avoid double-counting starts.

---

## Reusable Engineering Toolkit

Building your own **LeRobot** or **Isaac Lab** manipulation project? These self-contained modules can be adapted directly:

| Component | Path | What It Solves |
|---|---|---|
| **Compositional Coverage Checker** | [`packages/data_verification/`](packages/data_verification/) · [`my_specs/`](my_specs/README.md) | Extends OWL/SHACL ontology verification with `Object Relation` (pairwise offsets) & `Task Target` (`instruction × pose`) axes |
| **Zero-Overhead Auxiliary Spatial Head** | [`scripts/cp/aux_position.py`](scripts/cp/aux_position.py) | Supervises dual ResNet-18 encoders with simulator ground-truth poses during training (`0.12 cm` wrist error), then strips cleanly at export for 100% standard LeRobot inference |
| **Clause-Split Language Conditioning** | [`scripts/cp/text_embed.py`](scripts/cp/text_embed.py) · [`scripts/cp/add_text_embedding.py`](scripts/cp/add_text_embedding.py) | Adds order-sensitive `all-MiniLM-L6-v2` embeddings to Diffusion Policy & ACT via `observation.environment_state` with zero network code edits |
| **GPU-Batched Rollout Wrapper** | [`scripts/cp/rollout_policy_wrapper.py`](scripts/cp/rollout_policy_wrapper.py) | Accelerates unmodified `rollout.py` with GPU image batching, text conditioning & full 60 Hz trajectory logging (bit-identical parity verified by `tests/`) |
| **Stage & Paired Statistical Auditors** | [`scripts/cp/stage_report.py`](scripts/cp/stage_report.py) · [`scripts/cp/sequence_report.py`](scripts/cp/sequence_report.py) · [`scripts/cp/compare_paired.py`](scripts/cp/compare_paired.py) | Decomposes rollouts into lift/carry/place/plate-shift stages and runs exact McNemar, Fisher & Wilson CI tests |

---

## Pretrained Checkpoints & Datasets

All datasets (LeRobot v3 format) and final EMA checkpoints are publicly hosted on Hugging Face:

| Resource | Hugging Face Repository | Base Rev. | Highlights |
|---|---|---|---|
| **Cutlery Camera Dataset** | [wajason/tabletop-cutlery-img](https://huggingface.co/datasets/wajason/tabletop-cutlery-img) | `f4193fe` | 377 dual-camera episodes · 28/28 pose, 12/12 light, 16/16 relation |
| **Ordered Sequence Dataset** | [wajason/tabletop-sequence-img](https://huggingface.co/datasets/wajason/tabletop-sequence-img) | `f15d4b2` | 376 dual-camera episodes · 27/27 pose, 24/24 relation, 24/24 task-target |
| **Best Cutlery Policy (DP)** | [wajason/tabletop-cutlery-dp](https://huggingface.co/wajason/tabletop-cutlery-dp) | `1701685` | **243/256 (94.9%)** orig · **249/256 (97.3%)** RTX 4090 repeat |
| **Best Ordered Sequence Policy (DP)** | [wajason/tabletop-sequence-dp](https://huggingface.co/wajason/tabletop-sequence-dp) | `b6a3f15` | **239/256 (93.4%)** orig · **238/256 (93.0%)** RTX 4090 · **0/512** wrong order |

---

## Quickstart & Reproduction

### 1. Verify all 100 reported metrics & 247 unit tests (seconds, CPU-only, Linux/macOS/Windows)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # one-time setup
git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
uv run reproduce.py                               # recomputes all 100 metrics from raw logs
```

### 2. Run Isaac Sim evaluations or full training (Linux + NVIDIA RTX GPU)

Requires an RT-core NVIDIA GPU (verified on **RTX 6000 Ada**, **RTX 4090**, and **L40S**, drivers 570–580; A100/H100 support training and low-dim physics only). First run sets up Isaac Sim in `.venv-sim` (~20 GB).

```bash
# Pull both best checkpoints directly from Hugging Face
hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence

# Re-run 256-episode public evaluations on seed 42
uv run reproduce.py eval

# Re-run 3-model comparison or full end-to-end recording + training (~250 GB disk)
uv run reproduce.py compare
uv run reproduce.py train
```

---

## Engineering Roadmap

- [ ] **DART-style empty-grasp recovery dataset:** Record corrective trajectories initialized directly from finger-on-knife high-stop states (`>11.8 cm`) teaching gripper reopening and lateral re-approach.
- [ ] **Controlled obstacle-disentanglement benchmark:** Displace the blue cylinder off the box-to-bridge return line in `red → green` to separate visual obstacle interference from color-wording ambiguity.
- [ ] **Hierarchical System 2 + System 1 interface:** Pair a low-frequency VLM task monitor (1–5 Hz, open-vocabulary reasoning & failure retry triggering) with our 60 Hz Diffusion Policy motor controller.

---

## Documentation & Repository Layout

| Path | Description |
|---|---|
| [`reproduce.py`](reproduce.py) | Single CLI entry point (`check`, `eval`, `compare`, `train`) |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Package versions, seeds, hyperparameters, and single-step commands |
| [`docs/ordered_blocks.md`](docs/ordered_blocks.md) | Ordered two-block task definition, ontology axes, and clause-split text grounding |
| [`docs/methods.md`](docs/methods.md) | Custom demonstrators, coverage checks, and analysis utilities in `scripts/cp/` |
| [`docs/servers.md`](docs/servers.md) | Workstation and cloud GPU environment setup guide |
| [`packages/`](packages/) · [`eval/`](eval/) · [`profiles/`](profiles/) | Isaac Lab tasks, demonstrators, coverage checker, evaluation & collection configs |
| [`experiments/`](experiments/) · [`rtx/`](rtx/README.md) · [`results/`](results/README.md) | Training runners, RTX filming/eval scripts, and raw per-episode logs behind all 100 numbers |

## Citation

If you find this benchmark, coverage checker, or diagnostic tooling useful in your robotics research, please cite:

```bibtex
@misc{tabletop_policy_lab_2026,
  title  = {Tabletop Policy Lab: Robot Learning from Evaluation Feedback in Isaac Sim},
  author = {Hsiao, Yu-Jou and Wen, Po-Hao and Yu, Pei-Cheng and Huang, Tsung-Chun},
  year   = {2026},
  url    = {https://github.com/wajason/tabletop-policy-lab}
}
```

## Authors & Acknowledgments

Developed by **Group 1** (蕭語柔, 温柏皓, 余沛承, 黃琮竣) for the **TAICA Physical AI** program. Built upon the MIT-licensed [LeRobot](https://github.com/huggingface/lerobot), [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), and course starter framework; all custom demonstrators, tasks, ontology axes, and evaluation tools are documented in [`docs/methods.md`](docs/methods.md).

## License

Released under the [MIT License](LICENSE).
