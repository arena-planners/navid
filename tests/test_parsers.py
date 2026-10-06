from __future__ import annotations

import pytest

from planner import parse_navid, parse_uninavid


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("The next action is move forward 75 cm.", ["forward"] * 3),
        ("The next action is move forward 50 cm.", ["forward"] * 2),
        ("The next action is move forward 125 cm.", ["forward"] * 3),
        ("The next action is turn left 30 degree.", ["left"]),
        ("The next action is turn right 90 degree.", ["right"] * 3),
        ("The next action is turn right 45 degree.", ["right"]),
        ("The next action is stop.", ["stop"]),
        ("stop and turn left 30 degree.", ["stop"]),
    ],
)
def test_navid_outputs_expand_into_primitives(output: str, expected: list[str]):
    assert parse_navid(output) == expected


@pytest.mark.parametrize(
    "output",
    [
        "The next action is move forward 10 cm.",
        "The next action is turn left 15 degree.",
        "The next action is move forward -50 cm.",
        "The next action is move forward.",
        "I am not sure.",
        "",
    ],
)
def test_navid_outputs_without_a_primitive_parse_empty(output: str):
    assert parse_navid(output) == []


def test_navid_drops_the_last_character_like_upstream():
    assert parse_navid("stop") == []
    assert parse_navid("stop.") == ["stop"]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("forward forward left left", ["forward", "forward"]),
        ("left right forward stop", ["left", "right"]),
        ("stop stop stop stop", ["stop", "stop"]),
        ("forward stop", ["forward", "stop"]),
        ("right", ["right"]),
        ("forward, left.", ["forward", "left"]),
    ],
)
def test_uninavid_executes_the_first_two_words(output: str, expected: list[str]):
    assert parse_uninavid(output) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [("forward jump left", ["forward"]), ("go forward", []), ("", []), ("Forward left", [])],
)
def test_uninavid_cuts_at_the_first_unknown_word(output: str, expected: list[str]):
    assert parse_uninavid(output) == expected
