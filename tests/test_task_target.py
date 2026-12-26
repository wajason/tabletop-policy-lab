"""Task Target axis (data_verification/axes/task_target): target read from the task text, per-cell target counts, run placements."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_verification import compare_store, ingest_dataset, verify_store
from data_verification.axes.task_target.coverage import TargetRequirement, classify_target
from data_verification.dataset import OBJECT_POSITION_KEY_PREFIX, OBJECT_POSITION_NAMES
from data_verification.rollout_log import OBJECT_POSITION_FACTOR, ROLLOUT_LOG_VERSION

RED, BLUE = "red_block", "blue_block"
RED_TEXT = "pick up the triangle and place it into the storage box."
RED_COLOR_TEXT = "pick up the red object and place it into the storage box."
BLUE_TEXT = "pick up the cylinder and place it into the storage box."

SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:TaskTargetAxis ; cp:hasRequirement spec:red_t , spec:blue_t .
spec:red_t a cp:TargetPositionRequirement ;
    cp:hasTaskObject spec:red ; cp:targetPhrase "triangle" , "red object" ;
    cp:hasTargetArea spec:red_area ; cp:minEpisodesPerCell 1 .
spec:red a cp:TaskObject ; cp:name "red_block" .
spec:red_area a cp:TargetAreaConfiguration ;
    cp:areaXMin 0.0 ; cp:areaXMax 0.2 ; cp:areaYMin 0.0 ; cp:areaYMax 0.1 ; cp:numCellW 2 ; cp:numCellH 1 .
spec:blue_t a cp:TargetPositionRequirement ;
    cp:hasTaskObject spec:blue ; cp:targetPhrase "cylinder" , "blue object" ;
    cp:hasTargetArea spec:blue_area ; cp:minEpisodesPerCell 1 .
spec:blue a cp:TaskObject ; cp:name "blue_block" .
spec:blue_area a cp:TargetAreaConfiguration ;
    cp:areaXMin 0.0 ; cp:areaXMax 0.2 ; cp:areaYMin 0.0 ; cp:areaYMax 0.1 ; cp:numCellW 1 ; cp:numCellH 1 .
"""


def write_dataset(root: Path, episodes: list[dict]) -> Path:
    """episodes[i] = {"task": text, "red": (x, y), "blue": (x, y)}."""
    features = {
        "observation.state": {"dtype": "float32", "shape": [9], "names": None},
        f"{OBJECT_POSITION_KEY_PREFIX}{RED}": {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES},
        f"{OBJECT_POSITION_KEY_PREFIX}{BLUE}": {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES},
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    tasks = sorted({e["task"] for e in episodes})
    pq.write_table(pa.table({"task_index": list(range(len(tasks))), "__index_level_0__": tasks}), root / "meta" / "tasks.parquet")
    columns: dict[str, list] = {"episode_index": [], "frame_index": [], "task_index": [],
                                f"{OBJECT_POSITION_KEY_PREFIX}{RED}": [], f"{OBJECT_POSITION_KEY_PREFIX}{BLUE}": []}
    for i, e in enumerate(episodes):
        for frame in range(2):
            columns["episode_index"].append(i)
            columns["frame_index"].append(frame)
            columns["task_index"].append(tasks.index(e["task"]))
            columns[f"{OBJECT_POSITION_KEY_PREFIX}{RED}"].append([*e["red"], 0.9])
            columns[f"{OBJECT_POSITION_KEY_PREFIX}{BLUE}"].append([*e["blue"], 0.9])
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def ep(task: str, red=(0.05, 0.05), blue=(0.15, 0.05)) -> dict:
    return {"task": task, "red": red, "blue": blue}


def verify(tmp_path: Path, episodes: list[dict]):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", episodes), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC)
    (report,) = verify_store(store, [spec]).checks
    return store, report


def messages(report, severity: str) -> list[str]:
    assert not report.errors, report.errors
    return [f.message for f in (report.violations if severity == "Violation" else report.warnings)]


def test_target_is_read_from_the_text_longest_phrase_wins() -> None:
    def req(obj, phrases):
        return TargetRequirement(obj, obj, phrases, 0, 1, 0, 1, 1, 1, 1)

    reqs = [req("red", ["triangle", "red object"]), req("big", ["big red object"])]
    assert classify_target(reqs, RED_TEXT).obj == "red"
    assert classify_target(reqs, "put the big red object away").obj == "big"
    assert classify_target(reqs, "pick up the bridge") is None
    assert classify_target(reqs, None) is None


def test_every_target_cell_covered_passes(tmp_path: Path) -> None:
    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(RED_COLOR_TEXT, red=(0.15, 0.05)), ep(BLUE_TEXT)]
    _, report = verify(tmp_path, episodes)
    assert not messages(report, "Violation"), report.violations


def test_target_never_in_a_cell_fails(tmp_path: Path) -> None:
    # The red block starts in the right cell in episode 1, but blue is the target there.
    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(BLUE_TEXT, red=(0.15, 0.05)), ep(BLUE_TEXT)]
    _, report = verify(tmp_path, episodes)
    violations = messages(report, "Violation")
    assert len(violations) == 1 and "target 'red_block' cell (i=1, j=0)" in violations[0], violations


def test_episode_without_a_listed_target_is_a_warning(tmp_path: Path) -> None:
    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(RED_TEXT, red=(0.15, 0.05)), ep(BLUE_TEXT),
                ep("pick up the bridge and place it into the storage box.")]
    _, report = verify(tmp_path, episodes)
    assert not messages(report, "Violation")
    assert any("name none of the spec's targets" in m for m in messages(report, "Warning"))


def test_target_outside_its_area_is_not_counted(tmp_path: Path) -> None:
    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(RED_TEXT, red=(0.50, 0.05)), ep(BLUE_TEXT)]
    _, report = verify(tmp_path, episodes)
    assert any("outside its target area" in m for m in messages(report, "Warning"))
    assert any("cell (i=1, j=0)" in m for m in messages(report, "Violation"))


def write_log(path: Path, runs: list[tuple[str, tuple[float, float], str]], blue=(0.15, 0.05)) -> Path:
    """runs: (instruction, red position, status); blue at a fixed position."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x_eval.py", "eval_sha256": "0" * 64, "seed": 1}]
    for i, (text, red, status) in enumerate(runs):
        lines.append({"type": "episode", "episode": i, "status": status, "instruction": text,
                      "factors": {OBJECT_POSITION_FACTOR: {RED: [*red, 0.9], BLUE: [*blue, 0.9]}}})
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def test_comparison_places_runs_by_target_and_cell(tmp_path: Path) -> None:
    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(BLUE_TEXT, red=(0.15, 0.05)), ep(BLUE_TEXT)]
    store, _ = verify(tmp_path, episodes)
    log = write_log(tmp_path / "rollout" / "run.jsonl", [
        (RED_TEXT, (0.05, 0.05), "succeeded"),        # red target, covered cell
        (RED_COLOR_TEXT, (0.15, 0.05), "failed"),     # red target, cell never a red target in the data
        (BLUE_TEXT, (0.05, 0.05), "succeeded"),       # blue target, covered
    ])
    (result,) = compare_store(store, [tmp_path / "spec.ttl"], [log]).comparisons
    assert not result.errors, result.errors
    (axis,) = [c for c in result.axes if c.axis == "task_target"]
    assert axis.run_covered == {0: True, 1: False, 2: True}
    assert axis.targets[RED].runs_covered == 1 and axis.targets[RED].runs_uncovered == 1
    assert any("record episodes with it as the target" in line for line in axis.hint_lines())


def test_figures_show_the_target_cells(tmp_path: Path) -> None:
    from data_verification.figures import save_figures

    episodes = [ep(RED_TEXT, red=(0.05, 0.05)), ep(BLUE_TEXT, red=(0.15, 0.05)), ep(BLUE_TEXT)]
    store, _ = verify(tmp_path, episodes)
    paths = save_figures(store.root, verify_store(store, [tmp_path / "spec.ttl"]), comparisons=False)
    assert [p.name for p in paths] == ["spec__blue_block.png", "spec__red_block.png"] and all(p.stat().st_size > 1000 for p in paths)
    log = write_log(tmp_path / "rollout" / "run.jsonl", [(RED_TEXT, (0.05, 0.05), "succeeded"), (RED_TEXT, (0.15, 0.05), "failed"),
                                                         (RED_TEXT, (0.55, 0.05), "failed")])
    result = compare_store(store, [tmp_path / "spec.ttl"], [log])
    (axis,) = [c for c in result.comparisons[0].axes if c.axis == "task_target"]
    assert axis.cell_runs[RED] == {(0, 0): 1, (1, 0): 1, (5, 0): 1} and axis.cell_successes[RED][(0, 0)] == 1
    paths = save_figures(store.root, result, checks=False)
    assert [p.name for p in paths] == ["spec__run__blue_block.png", "spec__run__red_block.png"]
