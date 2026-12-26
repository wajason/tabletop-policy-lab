# Reproducibility checklist

`uv run reproduce.py` (check), `eval`, `compare` and `train` run everything below in the right order. This page lists what is fixed, and the single
commands behind it. All commands run from the main folder.

## What is fixed

| Item | Value |
|---|---|
| Simulator | Isaac Sim 5.1.0, Isaac Lab 2.3.2 (`requirements-sim.txt`, exact versions), Python 3.11 |
| Original simulator code | State of 14 December 2026: damping 10 for all joints, fork and knife at least 8 cm apart, start states drawn per episode. Results named `n42_*` and `n7_*` were measured with it. All other stored results were measured with the state of 27 November (damping 4 for the arm and 100 for the gripper, no minimum distance) |
| Training | LeRobot 0.4.4, PyTorch 2.7.0+cu126, diffusers 0.35.2 (`uv.lock`) |
| NVIDIA driver | 570 or 580 for everything with cameras |
| GPU | Cameras: L40S. Training and low-dimensional track: A100 |
| Control | 60 Hz, evaluation files `eval/cutlery_arrangement_eval.py` and `eval/toy_color_sequence_eval.py` |
| Success | The success term of the evaluation file; an episode that reaches its time limit is a failure |

| Seed | Used for |
|---|---|
| 1000 | Training of all reported policies (initial weights, order of the batches, noise) |
| 1000, 2000 | Close-pair experiment, two trainings per dataset |
| 520, 521 | Low-dimensional recordings: pick, cutlery |
| 521, 523 | Close-pair experiment: its pool of 653 episodes, 400 of the cutlery recording and 253 more |
| 7000 + 100k | Cutlery camera data, first round, part k |
| 9000 to 9600 | Cutlery camera data, second round |
| 8000 + 100k, 10000 + 100k | Pick camera data, first and second round, part k |
| 12000 + 100k | Camera data of the ordered blocks, part k |
| 201, 202 | Cutlery demonstrators, 512 episodes that no decision used |
| 42041 | Demonstrator of the ordered blocks, 128 episodes |
| 7 | Validation: all choices between policies and settings, with the same start states for every policy |
| 42 | Final result, once per task and simulator version, 256 episodes |

Seed 42 was also run on three early low-dimensional policies during development. No camera policy or setting was chosen with it.

Every counted episode has its own start state, drawn from the seed and its number. (In the version of 27 November they also depended on the number of
parallel environments: 16 for camera evaluations and 128 for low-dimensional ones.)
The physics runs on the GPU and is not identical bit by bit. Two evaluations of one policy on the same 256 starts gave 255 and 254 successes. A
reproduction agrees when its rate lies inside the 95% interval of the recorded result.

## Data

| Dataset | Episodes | Frames | Command |
|---|---|---|---|
| Cutlery, first round (final policy) | 377 | 423 817 | `bash rtx/run.sh record_parallel cutlery_arrangement cutlery_img_r1 376 4 16` |
| Cutlery, both rounds | 662 | 763 829 | first round, and `bash rtx/run.sh record cutlery_arrangement cutlery_img_r2a 94 47 9000 profiles/cutlery_arrangement/r3_wider.json` (`r2b` to `r2d`: seeds 9200, 9400, 9600; the last two were stopped after 48 episodes each) |
| Two blocks in order (all three policies) | 376 | 565,301 | `bash rtx/run.sh record_parallel toy_color_sequence sequence_img 376 4 16 47 12000` |
| Pick, first round | 376 | 254 994 | `bash rtx/run.sh record_parallel toy_color_pick colorpick_img_r1 376 4 16 47 8000` |
| Pick, second round (final policy) | 376 | 233 499 | `bash rtx/run.sh record_parallel toy_color_pick colorpick_img_r2 376 4 16 47 10000 carry_chain=1,disturb=0.03,lower_chain=0.05,lower_xy_delta=0.018,release_xy_tol=0.03` |

- [ ] Merge and check: `experiments/image/prepare.sh <task> <name>`. Expected: every recorded episode ends in success (`audit.txt`), and
  `RESULT: coverage spec met` for every spec (`verify.txt`). The results of our datasets are in `results/data/coverage_*.json`.
- [ ] Ordered blocks: add the instruction with `uv run python scripts/cp/add_text_embedding.py datasets/local/sequence_img datasets/local/sequence_img_text --clauses 2`.
  Pick: the same with `datasets/local/colorpick_img_r2 datasets/local/colorpick_img_r2lang` and without `--clauses`.

| Requirement (cells with enough episodes) | Cutlery | Ordered blocks | Pick |
|---|---|---|---|
| Light intensity x color temperature | 12 of 12 | 12 of 12 | 12 of 12 |
| Start position | fork 12 of 12, knife 16 of 16 | 9 of 9 for each block | 9 of 9 for each block |
| References in the instruction | 2 of 2 | 2 of 2 for each block | 2 of 2 for each block |
| Position of one object relative to another | 16 of 16 | 4 of 4 for each pair | 4 of 4 for each pair |
| Target block x start position | not applicable | 4 of 4 for each of the six orders (start of the first block) | 9 of 9 for each block |

## Training

```bash
# Diffusion Policy
AUX=0.1 STEPS=60000 ENC_PARTS=16 experiments/image/train.sh cutlery_img cutlery "--policy.down_dims=[256,512,1024]"
AUX=0.1 STEPS=60000 ENC_PARTS=16 experiments/image/train.sh sequence_img_text sequence "--policy.down_dims=[256,512,1024]"
# ACT
POLICY=act AUX=0.1 NAS=25 STEPS=7500 experiments/image/train.sh cutlery_img cutlery_act
POLICY=act AUX=0.1 NAS=25 STEPS=30000 experiments/image/train.sh sequence_img_text sequence_act
# SmolVLA, fine-tuned from lerobot/smolvla_base
POLICY=smolvla RECIPE=lerobot STEPS=3000 SAVE_FREQ=2500 KEEP_CKPTS=002500 experiments/image/train.sh cutlery_img cutlery_smolvla
POLICY=smolvla RECIPE=lerobot STEPS=10000 experiments/image/train.sh sequence_img sequence_smolvla
```

| | Diffusion Policy | ACT | SmolVLA |
|---|---|---|---|
| Parameters | 87 349 960 | 51 602 312 | 450 046 176, of which 99 880 992 are trained |
| Predicted, executed actions | 16, 8 | 100, 25 | 50, 50 |
| Learning rate | 1e-4 | 1e-5 | 1e-4 |
| Averaged weights, auxiliary loss | yes, yes | yes, yes | no, no |
| Instruction (ordered blocks) | sentence vectors | sentence vectors | text |

The numbers of steps differ, so the comparison is between these trained policies and not between the models with equal training.

The Diffusion Policies use the same parameters on all tasks:

| Parameter | Value |
|---|---|
| Policy | Diffusion Policy; ResNet-18 from random weights per camera, group normalization, 32 keypoints per spatial softmax |
| Input | Front and wrist image 480 x 640, random crop 432 x 576 in training, center crop at evaluation; joint positions; one time step |
| Sequence | 16 steps predicted, 8 executed per inference |
| U-Net | Channels 256, 512, 1024; kernel 5; step embedding 128 |
| Noise | 100 training steps, `squaredcos_cap_v2`; DDIM with 10 steps at evaluation |
| Optimizer | Adam, learning rate 1e-4, betas 0.95 and 0.999, weight decay 1e-6; cosine schedule with 500 warm-up steps |
| Training | 60 000 steps for cutlery and ordered blocks (ACT: 7 500 cutlery, 30 000 ordered blocks; SmolVLA: 2 500 of a 3 000-step schedule for cutlery, 10 000 for ordered blocks), batch 32, seed 1000, bf16 |
| Averaged weights | Decay 1 - (1 + step)^-0.75, at most 0.9999 |
| Auxiliary loss | Object positions from the image encoders, weight 0.1 |
| Text (not for the cutlery) | Frozen sentence embedding of the instruction: 384 values for the pick, 2 x 384 for the ordered blocks |

The header of `experiments/image/train.sh` explains every setting, and `train_config.json` in the checkpoint stores the complete configuration.
`ENC_PARTS` only lowers the GPU memory (4.4 GB instead of about 9 GB); the gradients are the same (`tests/test_train_ema.py`). The last checkpoint is
evaluated; none is chosen by its success rate.

## Evaluation

```bash
bash rtx/run.sh eval cutlery_arrangement checkpoints/cutlery final_cutlery 42 256
bash rtx/run.sh eval toy_color_sequence checkpoints/sequence final_sequence 42 256
bash rtx/run.sh eval cutlery_arrangement checkpoints/cutlery_act compare_cutlery_act 7 128      # the same for the other models and the other task
```

The cutlery policy is a standard LeRobot checkpoint and runs in the unchanged `scripts/rollout.py` as well:

```bash
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-diffusion --policy_checkpoint_path=checkpoints/cutlery \
  --device=cuda --enable_cameras --headless --eval_rounds=256 --num_envs=16 --seed=42
```

The policies for the blocks also read the text, which LeRobot's Diffusion Policy and ACT cannot do by themselves. `scripts/cp/rollout_policy_wrapper.py` gives it the
sentence embedding; the rest is the same script (`tests/test_rollout_policy_wrapper.py`).

- [ ] Metrics: `uv run python scripts/cp/evaluation_card.py <trace.npz> <rollout.jsonl> [--starts results/data/cutlery_starts_round1.csv]`
- [ ] Outcomes of the ordered blocks: `uv run python scripts/cp/sequence_report.py <rollout.jsonl> <trace.npz>`
- [ ] Two policies on the same starts: `uv run python scripts/cp/compare_paired.py <a.jsonl> <b.jsonl>`

## Low-dimensional track

No RT cores needed. The final cutlery data as an example (255 of 256 episodes):

```bash
export ENV_FRAME=robot EE_FEATURES=2 NUM_ENVS=128 NUM_SAVED=400 TRAINER=ema VARIANT=_ema TRAIN_ARGS="--policy.down_dims=[256,512,1024]"
SM_OPTS=carry_chain=1,disturb=0.03 experiments/lowdim/run_round.sh cutlery_arrangement n6d profiles/cutlery_arrangement/r1_wide.json v6 521 record verify train
experiments/lowdim/eval_variant.sh cutlery_arrangement cutlery_arrangement_lowdim_n6d_ema v7 NAS=8 SEED=7 \
  DATA=cutlery_arrangement_lowdim_n6d JOB=lowdim_cutlery_arrangement_lowdim_n6d_diffusion_ema
```

Other demonstrators: replace `v6` and `SM_OPTS`. Pick: `toy_color_pick`, name `cp4`, seed 520, `SM_OPTS=disturb=0.03`.

## Tests

`make test` runs all tests. They need no simulator.
