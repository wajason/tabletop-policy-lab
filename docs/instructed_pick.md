# Instructed pick: take the block that the text names

`HCIS-ToyColorPick-SingleArm-v0` uses the toy blocks scene: a bridge (green), a cylinder (blue), a triangle (red) and a
storage box. Every episode one block is the target. The instruction names it, by name ("pick up the triangle and place
it into the storage box.") or by colour ("pick up the red object ..."). The episode succeeds when the target is inside
the box and the other two blocks are not.

**Why this task.** In the other tasks the instruction never changes what the robot has to do, so a policy can
ignore it. Here the same scene requires different motions for different instructions. A policy that ignores the text
can at best guess the target (one in three), so the success rate measures whether the language is used. It also needs a
new kind of coverage: a dataset can cover every start position and every phrase and still never show the red block as
the target in one corner of its area.

## Environment

`packages/simulator/src/simulator/tasks/toy_color_pick/toy_color_pick_env_cfg.py`, derived from the toy blocks task:

| Part | Definition |
|---|---|
| Target | Drawn at every reset with equal probability per block, from its own random stream seeded with the environment's seed |
| Instruction | Built from the target and the reference form (name or colour) of the episode |
| Success | The target inside the box (the toy task's ranges in the box frame) and the other two blocks outside |
| Episode length | 30 s (the toy task allows 60 s for three blocks) |

The public evaluation is `eval/toy_color_pick_eval.py`: start positions within 3 cm of the toy task's public positions,
light intensity 2500 to 8000 and 3000 to 6500 K, both reference forms equally often, targets drawn uniformly.

## Demonstrations

`color_pick_v2.py` restricts the block state machine to the episode's target. Variant v6 (`docs/methods.md`) is
used for recording. The recorded task text is the episode's instruction, so nothing else has to be stored to know the
target.

## Verification: the Task Target axis

The provided axes check where every block starts and how the blocks are referred to, each on its own. The added axis
(`packages/data_verification/src/data_verification/axes/task_target/`) checks them together:

- **Requirement** (`cp:TargetPositionRequirement`): one block, the phrases that make it the target (`cp:targetPhrase`),
  an area with a grid, and the minimum number of episodes per cell in which this block is the target.
- **Verify** counts the target episodes per block and cell, and lists the cells below the minimum.
- **Compare** splits the rollouts by whether their combination of target and start cell is covered by the dataset.

The axis is registered like the provided ones, with its own ontology, SHACL shapes and figures
(`tests/test_task_target.py`). The specs are in `my_specs/toy_color_pick/`.

## Commands

```bash
# demonstrations (needs RT cores; see rtx/README.md)
bash rtx/run.sh record toy_color_pick colorpick_img_r1 200
# coverage, including the target axis
uv run python scripts/store.py ingest --dataset datasets/local/colorpick_img_r1
uv run python scripts/store.py verify --store stores/colorpick_img_r1 --spec my_specs/toy_color_pick/*.ttl
# evaluation
bash rtx/run.sh eval toy_color_pick <checkpoint> <tag>
```

## Low-dimensional check

LeRobot's Diffusion Policy has no language input. For the low-dimensional track,
`scripts/cp/add_text_embedding.py` appends a frozen sentence embedding of the instruction to
`observation.environment_state`. Training the same demonstrations with and without the embedding shows how much of the
success comes from the instruction.
