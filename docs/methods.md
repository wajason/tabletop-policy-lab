# What was added to the original code

Every addition is opt-in: without the new options, `scripts/datagen/generate.py`, `scripts/rollout.py` and the task configurations behave as in
the original.

## Demonstrators

`packages/simulator/src/simulator/datagen/state_machine/variants.py` lists the versions; v1 is the original state machine.

| Version | What it changes |
|---|---|
| v2 | Phases end when the hand has arrived, not after a fixed time; the joint gains and the success term of the evaluation |
| v3 | The sideways drift is corrected before the release |
| v4 | Missed grasps and misplaced pieces are picked again; grasps avoid the neighboring piece |
| v5 | The hand brakes and settles before the gripper closes; the piece on top goes first |
| v6 | Every command follows from positions only; the fork always goes first; one continuous rule for the place of the grasp |

Options for recording (`--sm_opts`):

- `disturb=0.03`: the hand is pushed off its path by a smooth random offset; the stored action is the correction (the idea of DART).
- `carry_chain=1`: the lift goes over into the carrying motion without a pause (v6b).
- `lower_chain`, `lower_xy_delta`, `release_xy_tol`: the hand goes down while it still moves toward the box (pick, second round; ordered blocks).

A JSON *profile* (`profiles/<task>/`) holds the start areas, light and text forms of a recording. `generate.py` stores the profile, version and
options in `<dataset>/meta/collection.json`.

| Profile | Content |
|---|---|
| `r1_wide.json` | First round: the public evaluation areas, widened |
| `cutlery_arrangement/r3_wider.json` | Second round: another 3 cm on every side |
| `eval_public.json` | The public evaluation |
| `cutlery_arrangement/eval_beyond.json` | Evaluation with areas 3 cm wider than the first requirement |

## Coverage

Two new axes in `packages/data_verification/src/data_verification/axes/`, each with ontology, SHACL shapes, counting, comparison and figures:

- **Object Relation**: the position of one object relative to another.
- **Task Target** ([details](instructed_pick.md)): every block has to be the target in every part of its area; for the
  [ordered blocks](ordered_blocks.md), every ordered pair in every part of the first block's area.

## Training and evaluation

| File | Purpose |
|---|---|
| `experiments/image/prepare.sh` | Merges recorded parts, audits them, runs `store.py ingest` and `verify` |
| `experiments/image/train.sh`, `scripts/cp/train_ema.py` | LeRobot's training with averaged weights, frames from memory, mixed precision and `torch.compile` |
| `scripts/cp/aux_position.py` | Additional loss: the image encoders also predict where the objects are. Used in training only; the checkpoint is a standard LeRobot policy |
| `scripts/cp/add_text_embedding.py` | Adds a sentence embedding of the task text to a dataset, for the tasks with blocks |
| `scripts/cp/smolvla_base.py` | Prepares the pretrained SmolVLA for this robot's cameras and joints |
| `scripts/cp/rollout_traced.py` | `scripts/rollout.py` with a read-only observer: trajectories, closings of the gripper |
| `scripts/cp/rollout_policy_wrapper.py` | Gives the sentence embedding to the policy and prepares the images in one batch on the GPU; the actions are identical |
| `scripts/cp/paired_rounds.py` | The same start states for every policy (only needed with the version of 27 November) |
| `eval/cutlery_arrangement_beyond_eval.py` | The public evaluation with start areas 3 cm wider |
| `eval/cutlery_arrangement_putdown_eval.py` | Both pieces have to lie on the table with the gripper open |
| `eval/toy_color_pick_putdown_eval.py` | The named block has to be released and lie still in the box for one second |

**Low-dimensional track.** `experiments/lowdim/run_round.sh` records, verifies, trains and evaluates with the object positions instead of images. It
needs no RT cores, so data and settings can be compared on any CUDA GPU.

## Analysis

| File | Purpose |
|---|---|
| `scripts/cp/evaluation_card.py` | All metrics of one evaluation, and success by coverage of the start |
| `scripts/cp/stage_report.py`, `colorpick_report.py`, `sequence_report.py` | How far every episode got; which block was taken; which failures broke the order |
| `scripts/cp/compare_paired.py`, `stats.py` | Exact McNemar test on the same starts; Wilson interval, Fisher test |
| `scripts/cp/target_gap_subsets.py`, `joint_gap_subsets.py`, `joint_gap_result.py` | Datasets that differ only in one combination of factors, and their comparison |
| `scripts/cp/unseen_instructions.py` | Which block the policy chooses for sentences that it never saw |
| `scripts/cp/heldout_check.py`, `instruction_check.py`, `wrist_view.py` | Checks of an image policy on recorded frames, without a simulator |
| `scripts/cp/descent_lead.py`, `speed_dependence.py`, `carry_lead.py` | What a policy can and cannot learn from a dataset |
| `scripts/cp/latency.py` | Time of one inference |

## Corrections in original files

- `scripts/store.py`: `verify --json` failed on decimal numbers in a spec, `compare --json` on light requirements.
- `scripts/datagen/generate.py`: the options named above; the defaults are unchanged.
