# Coverage requirements (specs) and why these values

The values of the three original axes were fixed before any policy was trained or evaluated. Task Target and Object Relation
are our additions; they are reported next to the original axes, never instead of them.

## Object Poses (VB-POSE), object position

**Area.** The public evaluation area of each object, widened on each side, because the policies should also
work outside it. The widening is bounded by where our demonstrator (state machine v2) still succeeds, measured with
physics-only reachability maps. The layout of the evaluation (which object is on which side) is kept.

| Task | Object | Public eval area (m) | Spec area (m) | Widening | Grid | Cell |
|---|---|---|---|---|---|---|
| Cutlery | knife | x 6.90–7.00, y 3.10–3.20 | x 6.87–7.03, y 3.07–3.23 | 3 cm | 4×4 | 4 cm |
| Cutlery | fork | x 7.00–7.10, y 3.00–3.10 | x 6.97–7.13, y 3.00–3.13 | 3 cm, not toward the plate | 4×3 | 4 cm |
| Toy blocks | green_block | x 3.42–3.48, y 0.79–0.85 | x 3.40–3.50, y 0.77–0.87 | 2 cm | 3×3 | 3.3 cm |
| Toy blocks | blue_block | x 3.30–3.36, y 0.79–0.85 | x 3.28–3.38, y 0.77–0.87 | 2 cm | 3×3 | 3.3 cm |
| Toy blocks | red_block | x 3.36–3.42, y 0.69–0.75 | x 3.34–3.44, y 0.67–0.77 | 2 cm | 3×3 | 3.3 cm |

- Cutlery: success drops for the knife far from the robot (y > 3.2) and when the two pieces overlap;
  the fork's evaluation area already touches the plate, so it is not widened toward it.
- Toy blocks: the evaluation areas are small (6 cm) and the blocks are close to each other; 2 cm.

**Cell size** is about the size of the object's grasp region (cutlery handle; 4 cm blocks), the scale at which the grasp has to change. **Minimum per cell: 3**, so that every region
has repeated examples rather than a single one. With 200 uniformly placed episodes the expected count
is 12.5 (knife), 16.7 (fork) and 22 (blocks) per cell.

**Second round of the cutlery data** (`cutlery_arrangement_round2/`, written on 25 December at 13:30, before any image policy had been
evaluated outside the first area). The low-dimensional policy succeeds in 72 of 78 episodes that start inside the first area and in 127 of 178
that start up to 3 cm outside it. The second requirement therefore adds these 3 cm on every side: knife x 6.84–7.06, y 3.04–3.26 in 6×6 cells, fork
x 6.94–7.16, y 3.00–3.16 in 6×4 cells (not toward the plate), cells of 3.7 to 4 cm, again at least 3 episodes per cell. The other axes are unchanged.

## Image Augmentations (V-AUG), lighting

Intensity 2000–9000 and colour temperature 2700–7000 K: the public evaluation range (2500–8000,
3000–6500 K) widened by about 10% on each end, for light that the public evaluation does not contain.
4 × 3 cells (1750 intensity units, 1433 K) with at least 5 episodes each, so that every combination of
dark/bright and warm/cool light is represented; 60 episodes at minimum, 16.7 expected per cell with
200 episodes.

## Object Properties (S-PROP), referring to objects by colour

The phrases are the evaluation's (unchanged). At least 40 episodes (20% of 200) per phrase: the
evaluation uses the name and the colour form equally often, and the shipped recording configuration
uses the colour form in only 1% of the episodes. Policies without language input (Diffusion Policy,
ACT) ignore the text, so this axis is a negative control for them.

## Object Relation (our axis), one object relative to another

`object_relation.ttl`, added on 24 December, after the low-dimensional datasets were recorded and before any image dataset.
Object Poses looks at one object at a time. Both cutlery areas can be filled while the fork never starts right beside the
knife, where early demonstrators took both pieces and early policies missed.

- **Cutlery:** fork minus knife, over the offsets that the public evaluation can produce (x 0 to 0.20 m, y -0.20 to 0 m),
  4 x 4 cells of 5 cm, at least 3 episodes per cell as in Object Poses.
- **Instructed pick:** target minus each other block, counted only when the text names this target (six requirements),
  2 x 2 cells (nearer or farther along each axis), at least 5 episodes per cell. This is target x distractor placement.

## Two blocks in order (`toy_color_sequence/`)

Fixed on 26 December before the first recording. Object Poses, lighting and Object Properties are those of the toy blocks above, with at least 30
episodes per phrase. Object Relation counts a block whenever the text names it, first or second: 2 x 2 cells for each of the six pairs of
blocks, at least 5 episodes per cell. Task Target counts every ordered pair on its own: each of the six orders in each of the 2 x 2 cells of its
first block, at least 5 episodes per cell. A dataset can cover every start and every block and still never show one of the orders.
