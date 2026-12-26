# Raw results

`uv run reproduce.py` reads these files and recomputes all results (`expected.json`).

- `camera/<evaluation>/rollout.jsonl`: start positions, light, instruction and outcome of every episode; `trace.npz`: 10 Hz trajectories of the
  hand and the objects, every closing of the gripper.
- `lowdim/*.jsonl`: evaluations of the policies that receive the object positions instead of images. `cutlery_pair_*`: trained with and without
  episodes in which fork and knife start close together, two training seeds each.
- `demonstrator/*.jsonl`: start positions and outcome of 256 attempts of every version of the cutlery demonstrator, per area; `sequence_v6.jsonl`: 128
  attempts of the program that demonstrates two blocks in order.
- `data/`: start states of the cutlery demonstrations, coverage results of the four camera datasets, choices when only the
  text is changed and for unseen sentences.

| Evaluation | Policy | Start areas | Seed |
|---|---|---|---|
| `n42_cutlery`, `n42_sequence`, `n42_pick` | **Final policies, simulator of 14 December** | public | 42 |
| `n7_cutlery_*`, `n7_sequence_*` | Diffusion Policy, ACT and SmolVLA, simulator of 14 December | public | 7 |
| `f42_cutlery`, `f42_pick` | Final policies, simulator of 27 November, as all rows below | public | 42 |
| `s1_dp_aux`, `s2_dp_aux_nas8` | Cutlery, first round (final) | public | 7 |
| `s3_dp_aux_beyond` | Cutlery, first round (final) | 3 cm wider | 7 |
| `t2_cutlery_public`, `t2_cutlery_beyond` | Cutlery, second round | public, 3 cm wider | 7 |
| `s1_pick_nolang` | Pick, first round, without the text | public | 7 |
| `s1_pick_lang`, `s2_pick_lang_nas8` | Pick, first round | public | 7 |
| `t2_pick_lang2` | Pick, second round (final) | public | 7 |
