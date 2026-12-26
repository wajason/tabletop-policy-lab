"""The offline success terms: the instructed pick's rule and the reading of its instructions."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from eval_success import BOX_POS, target_of, toy_blocks_collection, toy_color_pick  # noqa: E402

IN, OUT = BOX_POS + [0.0, 0.0, 0.05], BOX_POS + [0.4, 0.0, 0.05]


def positions(**inside):
    return {f"{c}_block": np.stack([IN if inside.get(c) else OUT]) for c in ("green", "blue", "red")}


def test_only_the_target_counts():
    assert toy_color_pick(positions(blue=True), "blue_block")[0]
    assert not toy_color_pick(positions(red=True), "blue_block")[0]
    assert not toy_color_pick(positions(blue=True, red=True), "blue_block")[0]
    assert not toy_color_pick(positions(), "blue_block")[0]
    assert toy_blocks_collection(positions(blue=True, red=True, green=True))[0]


def test_instruction_names_one_block():
    assert target_of("pick up the cylinder and place it into the storage box.") == "blue_block"
    assert target_of("pick up the green object and place it into the storage box.") == "green_block"
    assert target_of("Put all the toys into the storage box.") is None
