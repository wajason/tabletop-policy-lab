# Tabletop Policy Lab

[中文說明](README.zh-TW.md) · **TAICA Physical AI — Group 1** (蕭語柔, 温柏皓, 余沛承, 黃琮竣)

Camera-based visuomotor manipulation policies for a 7-DoF Franka arm in NVIDIA Isaac Sim. Every final policy observes **only** two RGB cameras (front + wrist), 9 joint positions, and the language instruction—never ground-truth object poses.

<p align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/media/cutlery_demo.gif" alt="Cutlery Arrangement Demo" width="100%"><br>
        <b>Entry Level — Cutlery Arrangement</b><br>
        <code>243/256 (94.9%)</code> · public seed 42, run once
      </td>
      <td align="center" width="50%">
        <img src="docs/media/sequence_demo.gif" alt="Ordered Two-Block Demo" width="100%"><br>
        <b>Advanced Level — Ordered Two-Block Sequence</b><br>
        <code>239/256 (93.4%)</code> · <b>0/256</b> wrong-order errors
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/media/3models_compare.gif" alt="3-Model Same-Start Comparison" width="88%"><br>
        <b>Same-Start 3-Model Comparison (Ordered Task, seed 7)</b><br>
        Diffusion Policy succeeds (<code>64/64 = 100.0%</code>) vs. ACT (<code>43/64 = 67.2%</code>) and SmolVLA (<code>37/64 = 57.8%</code>)
      </td>
    </tr>
  </table>
</p>

## Headline Results

| Task / Evaluation | Protocol | Result | Key Detail |
|---|---|---|---|
| **Cutlery arrangement** (Entry Level) | Public seed 42, 256 eps, run once | **243 of 256 episodes (94.9%)** | Fork left, knife right of plate within 40 s |
| **Ordered two-block sequence** (Advanced Level) | Public seed 42, 256 eps, run once | **239 of 256 episodes (93.4%)** | **0/256** wrong order; **256/256** first-block grounding |
| **Out-of-coverage stress test** ($\pm 7$ cm starts) | Validation seed 7, 64 eps (2 cm beyond $\pm 5$ cm training) | **53/64 (82.8%)** | **0/64** wrong order; **64/64** first-block grounding |

**Three architectures trained on identical demonstrations** (validation seed 7, 64 common start states per task):

| Model | Cutlery arrangement | Ordered two-block sequence | Training steps (cutlery / ordered) |
|---|---|---|---|
| **Diffusion Policy** (final) | **61 of 64 episodes (95.3%)** | **64 of 64 episodes (100.0%)** | 60,000 / 60,000 |
| **ACT** | 52 of 64 episodes (81.3%) | 43 of 64 episodes (67.2%) | 7,500 / 30,000 |
| **SmolVLA** | 39 of 64 episodes (60.9%) | 37 of 64 episodes (57.8%) | 2,500 / 10,000 |

## Key Findings

1. **Demonstrator observability matters more than demonstrator success:** A 100%-reliable velocity-braking demonstrator (v5) yielded only 41.0% policy success; switching to position-only Markovian rules, pause removal, and DART recovery pushes raised the same model from 43/256 (baseline) to 255/256 (low-dim) and 243/256 (camera).
2. **Clause-split unit-norm text embeddings solve order collapse:** Whole-sentence embeddings collapse opposite orders (min distance `0.076`), whereas splitting at `", then"` lifts separation to `0.591`, achieving **0/256 wrong-order failures**.
3. **Marginal coverage hides compositional gaps:** Datasets passing every marginal course axis still dropped from 91.8% to 53.9% ($p = 3.7\times10^{-22}$) under joint target-position gaps, uncovered directly by our new `Task Target` and `Object Relation` ontology axes.

## Pretrained Checkpoints & Datasets (Hugging Face)

| Resource | Hugging Face Link | Commit |
|---|---|---|
| **Cutlery Dataset** (377 camera episodes, LeRobot v3) | [wajason/tabletop-cutlery-img](https://huggingface.co/datasets/wajason/tabletop-cutlery-img) | `f4193fe` |
| **Ordered Sequence Dataset** (376 camera episodes, LeRobot v3) | [wajason/tabletop-sequence-img](https://huggingface.co/datasets/wajason/tabletop-sequence-img) | `f15d4b2` |
| **Best Cutlery Policy** (Diffusion Policy, 243/256) | [wajason/tabletop-cutlery-dp](https://huggingface.co/wajason/tabletop-cutlery-dp) | `1701685` |
| **Best Ordered Sequence Policy** (Diffusion Policy, 239/256) | [wajason/tabletop-sequence-dp](https://huggingface.co/wajason/tabletop-sequence-dp) | `b6a3f15` |

## Quickstart & Reproduction

### 1. Verify all 100 reported results (seconds, no GPU needed, Linux/macOS/Windows)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # one-time setup
git clone https://github.com/wajason/tabletop-policy-lab.git && cd tabletop-policy-lab
uv run reproduce.py
```

### 2. Run simulator evaluations or full training (Linux + NVIDIA RTX GPU)

Requires Linux with an RT-core NVIDIA GPU (tested on **NVIDIA RTX 6000 Ada** 48 GB and L40S, driver 570 or 580; A100/H100 lack RT cores and support training/low-dim only). First run installs Isaac Sim (`.venv-sim`, ~20 GB).

```bash
# Download the two best final checkpoints from Hugging Face (or place checkpoints.zip in repo root)
hf download wajason/tabletop-cutlery-dp --local-dir checkpoints/cutlery
hf download wajason/tabletop-sequence-dp --local-dir checkpoints/sequence

# Re-run public evaluations (256 episodes per task)
uv run reproduce.py eval

# Re-run 3-model comparison (requires all 6 checkpoints) or full end-to-end pipeline (~250 GB disk)
uv run reproduce.py compare
uv run reproduce.py train
```

## Repository Layout

| Path | Description |
|---|---|
| [`reproduce.py`](reproduce.py) | Single entry point (`check`, `eval`, `compare`, `train`) |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Versions, seeds, hyperparameters, and single-step commands |
| [`docs/ordered_blocks.md`](docs/ordered_blocks.md) | Ordered two-block task definition, ontology axes, and clause-split text grounding |
| [`docs/methods.md`](docs/methods.md) | Custom demonstrators, coverage checks, and analysis utilities in `scripts/cp/` |
| [`docs/servers.md`](docs/servers.md) | Step-by-step workstation / cloud GPU setup guide |
| [`packages/`](packages/) | Simulator environments, scripted demonstrators, and ontology coverage checker |
| [`my_specs/`](my_specs/README.md) · [`eval/`](eval/) · [`profiles/`](profiles/) | Coverage specs, evaluation configs, and collection profiles |
| [`experiments/`](experiments/) · [`rtx/`](rtx/README.md) | Training scripts and RT-core camera recording/evaluation runners |
| [`results/`](results/README.md) | Raw per-episode rollout logs behind all 100 verified numbers |

## License

MIT, see [LICENSE](LICENSE). Simulator tasks, ontology verification base, and `scripts/rollout.py` build on the MIT-licensed course starter code; all extensions are documented in [`docs/methods.md`](docs/methods.md).
