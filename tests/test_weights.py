from __future__ import annotations

import gc
import math

import pytest
import torch
from arena_planners import weights
from conftest import INSTRUCTION, corridor_frame

import planner
from planner import COMMANDS, PARSERS, VARIANTS, Model, Navid, Step, Variant

_STEPS = 12
_EVA_DEST = "model/eva_vit_g.pth"


def _missing(variant: Variant) -> list[str]:
    prefix = f"model/{variant.model_dir}/"
    dests = [e.dest for e in weights.read(planner._DIR) if e.dest.startswith(prefix) or e.dest == _EVA_DEST]
    return [dest for dest in dests if not (planner._DIR / dest).is_file()]


def _advance(pose: list[float], command: str) -> list[float]:
    x, y, yaw = pose
    if command == "forward":
        return [x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw), yaw]
    return [x, y, yaw + math.radians(30.0) * (1.0 if command == "left" else -1.0)]


def _shown(navid: Navid) -> int:
    return navid.episode.seen - len(navid.episode.frames)


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def navid(request) -> Navid:
    variant = VARIANTS[request.param]
    if missing := _missing(variant):
        pytest.skip(f"{variant.name} weights missing ({missing[0]} and {len(missing) - 1} more), fetch navid")
    if not torch.cuda.is_available():
        pytest.skip("the 7B checkpoints need CUDA")
    torch.cuda.reset_peak_memory_stats()
    navid = Navid(Model(variant, torch.device("cuda")), seed=0)
    print(f"\n{variant.name}: loaded, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")
    yield navid
    navid.model.model = None
    navid.model.pixels = None
    gc.collect()
    torch.cuda.empty_cache()


def test_short_episode_yields_valid_primitives(navid: Navid):
    variant = navid.model.variant
    navid.reset({"instruction": INSTRUCTION, "signal": "arrived"})
    pose = [0.0, 0.0, 0.0]
    calls = []
    for i in range(_STEPS):
        before = navid.episode.seen
        step = navid.step({"rgb": corridor_frame(*pose, seed=i)})
        assert step.command in COMMANDS or step == Step(signal="arrived")
        if navid.episode.seen > before and not navid.episode.frames:
            calls.append((i, navid.last_output, navid.last_latency_s, step))
            print(
                f"{variant.name} step {i:2d} frames {navid.episode.seen:2d}: {navid.last_output!r} -> "
                f"{PARSERS[variant.name](navid.last_output)} ({navid.last_latency_s:.2f} s)"
            )
        if navid.episode.stopped:
            break
        pose = _advance(pose, step.command)
    print(f"{variant.name}: {len(calls)} calls, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    assert calls
    assert all(PARSERS[variant.name](output) for _, output, _, _ in calls)
    if variant.keep_history:
        assert navid.model.pixels.shape[0] == _shown(navid)
    else:
        assert navid.model.model.get_model().feat_cache.shape[0] == _shown(navid)


def test_reset_clears_history_and_reseeds_sampling(navid: Navid):
    frame = corridor_frame(0.0, 0.0, 0.0)
    outputs = []
    for _ in range(2):
        navid.reset({"instruction": INSTRUCTION, "signal": "arrived"})
        assert navid.model.pixels is None
        navid.step({"rgb": frame})
        assert _shown(navid) == 1
        outputs.append(navid.last_output)
    print(f"{navid.model.variant.name}: first answer {outputs[0]!r} twice")
    assert outputs[0] == outputs[1]
