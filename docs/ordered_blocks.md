# Two blocks in order

`HCIS-ToyColorSequence-SingleArm-v0`: *"put the triangle into the storage box first, then the cylinder."* The scene holds a bridge (green), a
cylinder (blue), a triangle (red) and a storage box. The text names two of the blocks and their order; the third block stays outside.

**Why this task.** One scene asks for six different behaviors, so the text decides what the arm does. The order cannot be seen in the final
picture: a policy that ignores it can still put the right two blocks into the box and fails.

| Part | Definition |
|---|---|
| Instruction | 6 ordered pairs x 2 wordings (name or color) = 12 sentences, drawn per episode from the seed and the episode number |
| Success | Both named blocks in the box, the first one before the second, the third outside, the gripper open, and neither block moves more than 5 mm for one second |
| Time limit | 60 s |
| Failure classes | wrong order, third block, not put down, only the first block, no block (`scripts/cp/sequence_report.py`) |

Files: the task in `packages/simulator/src/simulator/tasks/toy_color_sequence/`, the demonstrating program
`datagen/state_machine/color_sequence_v2.py`, the evaluation `eval/toy_color_sequence_eval.py`, the recording settings
`profiles/toy_color_sequence/`, the requirements `my_specs/toy_color_sequence/`, the tests `tests/test_color_sequence.py`.

## Coverage

The Task Target axis counts every ordered pair on its own: each of the six orders has to be recorded in every part of the first block's area.
The other axes (start position, light, wording, position of one block relative to another) are the same as for the single pick.

## How the policies read the text

- **Diffusion Policy, ACT**: a frozen sentence encoder (all-MiniLM-L6-v2) turns the text into numbers that are added to the observation. One
  vector for the whole sentence hardly changes when the order is swapped: the smallest distance between two orders is 0.076. The sentence is
  therefore split at the comma and each half is encoded on its own (`add_text_embedding.py --clauses 2`, 768 values); the smallest distance is
  then 0.591.
- **SmolVLA** reads the sentence with its own language model.

## Commands

```bash
bash rtx/run.sh record_parallel toy_color_sequence sequence_img 376 4 16 47 12000
experiments/image/prepare.sh toy_color_sequence sequence_img
uv run python scripts/cp/add_text_embedding.py datasets/local/sequence_img datasets/local/sequence_img_text --clauses 2
bash rtx/run.sh eval toy_color_sequence <policy folder> <tag> [seed] [episodes]
uv run python scripts/cp/sequence_report.py outputs/rtx/eval/<tag>/rollout.jsonl outputs/rtx/eval/<tag>/trace.npz
```
