from __future__ import annotations

import numpy as np
import pytest

from planner import Episode, Step


def _frames(n: int) -> list[np.ndarray]:
    return [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(n)]


def test_first_observation_asks_the_model():
    episode = Episode("go to the door")
    frame = _frames(1)[0]
    assert episode.observe(frame) is None
    assert episode.seen == 1
    assert episode.take_frames() == [frame]
    assert episode.take_frames() == []


def test_queued_primitives_run_one_per_observation_without_the_model():
    episode = Episode("go to the door")
    frames = _frames(4)
    assert episode.observe(frames[0]) is None
    episode.take_frames()
    assert episode.decide(["forward", "forward", "forward"]) == Step(command="forward")
    assert episode.observe(frames[1]) == Step(command="forward")
    assert episode.observe(frames[2]) == Step(command="forward")
    assert episode.observe(frames[3]) is None
    assert [int(f[0, 0, 0]) for f in episode.take_frames()] == [1, 2, 3]
    assert episode.seen == 4


def test_empty_action_list_falls_back_to_one_forward():
    episode = Episode("go to the door")
    episode.observe(_frames(1)[0])
    assert episode.decide([]) == Step(command="forward")
    assert episode.queue == []


@pytest.mark.parametrize(("signal", "expected"), [("arrived", Step(signal="arrived")), ("", Step())])
def test_stop_latches_and_signals_only_when_asked(signal: str, expected: Step):
    episode = Episode("go to the door", signal)
    episode.observe(_frames(1)[0])
    assert episode.decide(["stop", "forward"]) == expected
    assert episode.stopped
    assert episode.queue == []
    assert episode.latched() == expected


def test_queued_stop_latches_after_the_moves_before_it():
    episode = Episode("go to the door", "arrived")
    frames = _frames(2)
    episode.observe(frames[0])
    assert episode.decide(["forward", "stop"]) == Step(command="forward")
    assert not episode.stopped
    assert episode.observe(frames[1]) == Step(signal="arrived")
    assert episode.stopped
