"""The ordered two-block task: which episodes count as a success, how instructions are read, and the two-clause embedding."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/cp"))
from eval_success import BOX_POS, pair_of, target_of, toy_color_sequence  # noqa: E402
from sequence_report import classify  # noqa: E402
from text_embed import TextEncoder, split_clauses  # noqa: E402

BLOCKS = ("green_block", "blue_block", "red_block")
OUT, IN = np.array([3.4, 0.8, 0.45]), BOX_POS + [0, 0, 0.02]
TEXT = "put the triangle into the storage box first, then the cylinder."


def track(**enter: int) -> dict[str, np.ndarray]:
    """Positions over 10 frames: every named block is in the box from the given frame on."""
    return {b: np.stack([IN if t >= enter.get(b.split("_")[0], 99) else OUT for t in range(10)]) for b in BLOCKS}


def test_only_the_stated_order_counts() -> None:
    ok = toy_color_sequence(track(red=3, blue=6), "red_block", "blue_block")
    assert ok.tolist() == [False] * 6 + [True] * 4
    assert not toy_color_sequence(track(red=6, blue=3), "red_block", "blue_block").any()
    assert not toy_color_sequence(track(red=3), "red_block", "blue_block").any()
    assert not toy_color_sequence(track(red=3, blue=6, green=8), "red_block", "blue_block")[-1]


def test_instruction_names_the_pair() -> None:
    assert pair_of(TEXT) == ("red_block", "blue_block") and target_of(TEXT) is None
    assert pair_of("put the green object into the storage box first, then the red object.") == ("green_block", "red_block")
    assert pair_of("pick up the triangle and place it into the storage box.") is None


def test_tracker_agrees_with_the_audit() -> None:
    torch = pytest.importorskip("torch")
    source = (ROOT / "packages/simulator/src/simulator/tasks/toy_color_sequence/toy_color_sequence_env_cfg.py").read_text()
    space = {"torch": torch}
    exec("class OrderTracker" + source.split("class OrderTracker")[1].split("\nclass pair_put_down")[0], space)  # noqa: S102 - needs no simulator
    for enter in itertools.product((2, 4, 6, 99), repeat=3):
        pos = track(**dict(zip(("green", "blue", "red"), enter)))
        for first, second in itertools.permutations(range(3), 2):
            tracker = space["OrderTracker"](1, "cpu")
            live = [bool(tracker.update(torch.tensor([[t >= e for e in enter]]), torch.tensor([first]), torch.tensor([second]))[0]) for t in range(10)]
            assert live == toy_color_sequence(pos, BLOCKS[first], BLOCKS[second]).tolist(), (enter, first, second)


def test_two_clauses_tell_the_order_apart() -> None:
    assert split_clauses(TEXT, 2) == ["put the triangle into the storage box first", "the cylinder."]
    with pytest.raises(ValueError):
        split_clauses("pick up the triangle and place it into the storage box.", 2)
    try:
        encoder = TextEncoder(clauses=2)
    except OSError:
        pytest.skip("the sentence encoder is not in the local cache")
    a, b = encoder.encode([TEXT, "put the cylinder into the storage box first, then the triangle."])
    assert a.shape == (768,) and np.linalg.norm(a - b) > 0.5


def test_every_pair_has_a_requirement() -> None:
    assert importlib.util.find_spec("rdflib")
    from rdflib import Graph, Namespace

    cp = Namespace("http://taica.course/cp/ontology#")
    spec = Graph().parse(ROOT / "my_specs/toy_color_sequence/task_target.ttl")
    phrases = [str(p) for p in spec.objects(None, cp.targetPhrase)]
    assert len(phrases) == 12 and {pair_of(f"put the {p}.") for p in phrases} == set(itertools.permutations(BLOCKS, 2))


@pytest.mark.parametrize("entry, outcome", [((50, 90, -1), "not_put_down"), ((90, 50, -1), "wrong_order"), ((-1, 50, -1), "wrong_order"),
                                            ((50, -1, -1), "only_first"), ((50, -1, 70), "third_block"), ((-1, -1, 9), "third_block"),
                                            ((-1, -1, -1), "none_in_box"), ((50, 90, 95), "third_block")])
def test_failures_are_told_apart(entry, outcome) -> None:
    """The first named block is the bridge (index 0), the second the cylinder (index 1)."""
    assert classify(np.array(entry), 0, 1, False) == outcome
    assert classify(np.array(entry), 0, 1, True) == "success"
