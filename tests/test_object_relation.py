"""Object Relation axis: offsets between two start positions, per-cell counts, restriction by the task text, run placements."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_task_target import BLUE_TEXT, RED_TEXT, ep, write_dataset, write_log

from data_verification import compare_store, ingest_dataset, verify_store

SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .
spec:axis a cp:ObjectRelationAxis ; cp:hasRequirement spec:r .
spec:r a cp:RelativePositionRequirement ;
    cp:hasTaskObject spec:red ; cp:relativeTo spec:REF ; cp:hasOffsetArea spec:area ; cp:minEpisodesPerCell 1 %s .
spec:red a cp:TaskObject ; cp:name "red_block" .
spec:blue a cp:TaskObject ; cp:name "blue_block" .
spec:area a cp:OffsetAreaConfiguration ;
    cp:areaXMin -0.2 ; cp:areaXMax 0.2 ; cp:areaYMin -0.1 ; cp:areaYMax 0.1 ; cp:numCellW 2 ; cp:numCellH 1 .
"""
LEFT, RIGHT = dict(red=(0.0, 0.0), blue=(0.1, 0.0)), dict(red=(0.1, 0.0), blue=(0.0, 0.0))


def run_verify(tmp_path: Path, episodes: list[dict], extra: str = "", ref: str = "blue"):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", episodes), tmp_path / "stores")
    spec = tmp_path / "relation.ttl"
    spec.write_text((SPEC % extra).replace("spec:REF", f"spec:{ref}"))
    (report,) = verify_store(store, [spec]).checks
    return store, spec, report


def test_both_sides_demonstrated_passes_and_one_side_fails(tmp_path: Path) -> None:
    _, _, report = run_verify(tmp_path / "a", [ep(RED_TEXT, **LEFT), ep(RED_TEXT, **RIGHT)])
    assert not report.errors and not report.violations
    _, _, report = run_verify(tmp_path / "b", [ep(RED_TEXT, **LEFT), ep(RED_TEXT, **LEFT)])
    assert [v.message for v in report.violations if "cell (i=1, j=0)" in v.message and "has 0 episode(s)" in v.message]
    assert len(report.violations) == 1


def test_only_the_named_instructions_count(tmp_path: Path) -> None:
    episodes = [ep(RED_TEXT, **LEFT), ep(BLUE_TEXT, **RIGHT)]
    _, _, report = run_verify(tmp_path, episodes, extra='; cp:whenTextContains "triangle" , "red object"')
    assert len(report.violations) == 1 and "cell (i=1, j=0)" in report.violations[0].message


def test_offset_outside_the_rectangle_is_a_warning(tmp_path: Path) -> None:
    far = dict(red=(0.9, 0.0), blue=(0.0, 0.0))
    _, _, report = run_verify(tmp_path, [ep(RED_TEXT, **LEFT), ep(RED_TEXT, **RIGHT), ep(RED_TEXT, **far)])
    assert not report.violations and any("outside its rectangle in 1 episode" in w.message for w in report.warnings)


def test_an_object_relative_to_itself_is_rejected(tmp_path: Path) -> None:
    _, _, report = run_verify(tmp_path, [ep(RED_TEXT, **LEFT), ep(RED_TEXT, **RIGHT)], ref="red")
    assert report.errors or any("another object" in v.message for v in report.violations)


@pytest.mark.parametrize("offset, covered", [(LEFT, True), (RIGHT, False)])
def test_run_is_covered_by_its_offset(tmp_path: Path, offset: dict, covered: bool) -> None:
    store, spec, _ = run_verify(tmp_path, [ep(RED_TEXT, **LEFT), ep(RED_TEXT, **LEFT)])
    log = write_log(tmp_path / "rollout" / "run.jsonl", [(RED_TEXT, offset["red"], "succeeded")], blue=offset["blue"])
    (result,) = compare_store(store, [spec], [log]).comparisons
    assert not result.errors, result.errors
    (axis,) = [a for a in result.axes if a.axis == "object_relation"]
    assert axis.run_covered == {0: covered}
    assert bool(axis.hint_lines()) != covered


@pytest.mark.parametrize("distance, required", [("0.22", True), ("0.23", False)])
def test_cells_closer_than_the_minimum_distance_are_not_required(tmp_path: Path, distance: str, required: bool) -> None:
    # both cells reach 0.2 m in x and 0.1 m in y, so their farthest corner is 0.2236 m away
    path = tmp_path / "d"
    store, _ = ingest_dataset(write_dataset(path / "ds", [ep(RED_TEXT, **LEFT)]), path / "stores")
    spec = path / "relation.ttl"
    spec.write_text((SPEC % "").replace("spec:REF", "spec:blue").replace("cp:numCellH 1 .", f"cp:numCellH 1 ; cp:minDistance {distance} ."))
    (report,) = verify_store(store, [spec]).checks
    assert not report.errors, report.errors
    assert bool(report.violations) == required
