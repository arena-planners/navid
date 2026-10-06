from __future__ import annotations

import importlib
import json

import pytest
import torch

import planner
from planner import IMAGE_TOKEN_INDEX, SPECIAL_TOKENS, VARIANTS, SpecialIds, chat_prompt, splice, stop_string

_SPECIAL = SpecialIds(*(torch.tensor([32000 + i]) for i in (0, 1, 2, 3, 4, 5)))
_SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def _tokenizer_dir(name: str):
    return planner._MODEL / VARIANTS[name].model_dir


def test_splice_wraps_the_image_token_in_navigation_markers():
    tokens = torch.tensor([1, 10, 11, IMAGE_TOKEN_INDEX, 12, 13])
    wrapped = [32000, 32005, IMAGE_TOKEN_INDEX, 32001, 32002, 32003, 32004]
    assert splice(tokens, _SPECIAL).tolist() == [1, 10, 11, *wrapped, 12, 13]


def test_splice_handles_every_image_token_and_a_trailing_one():
    tokens = torch.tensor([1, IMAGE_TOKEN_INDEX, 7, IMAGE_TOKEN_INDEX])
    wrapped = [32000, 32005, IMAGE_TOKEN_INDEX, 32001, 32002, 32003, 32004]
    assert splice(tokens, _SPECIAL).tolist() == [1, *wrapped, 7, *wrapped]


def test_splice_without_image_token_is_identity():
    tokens = torch.tensor([1, 2, 3])
    assert torch.equal(splice(tokens, _SPECIAL), tokens)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_chat_prompt_matches_upstream_layout(name: str):
    conversation = importlib.import_module(f"{VARIANTS[name].package}.conversation")
    prompt, question = chat_prompt(conversation, VARIANTS[name].prompt, "go to the door")
    navigation = VARIANTS[name].prompt.format("go to the door").replace("<image>", "")
    assert prompt == f"{_SYSTEM} USER: <image>\n{navigation} ASSISTANT:"
    assert question == navigation
    assert "current observation . Your assigned task is: 'go to the door'." in question
    assert importlib.import_module(f"{VARIANTS[name].package}.constants").NAVIGATION_IDENTIFIER in question
    assert stop_string(conversation) == "</s>"


def test_variant_prompts_differ_only_in_the_action_request():
    navid, uninavid = VARIANTS["navid"].prompt, VARIANTS["uninavid"].prompt
    shared = navid[: navid.index("Analyze")]
    assert uninavid.startswith(shared)
    assert navid.endswith("or moving forward a certain distance.")
    assert uninavid.endswith("one of the following: forward, left, right, or stop.")


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="navid, uninavid|'navid', 'uninavid'"):
        planner.variant_from_config({"variant": "navila"})


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_real_tokenizer_maps_each_marker_to_its_added_token(name: str):
    path = _tokenizer_dir(name)
    if not (path / "tokenizer.model").is_file():
        pytest.skip(f"no tokenizer at {path}, fetch the navid weights")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
    added = json.loads((path / "added_tokens.json").read_text())
    special = SpecialIds.from_tokenizer(tokenizer)
    assert [t.tolist() for t in vars(special).values()] == [[added[token]] for token in SPECIAL_TOKENS]


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_real_tokenizer_builds_one_spliced_image_slot(name: str):
    path = _tokenizer_dir(name)
    if not (path / "tokenizer.model").is_file():
        pytest.skip(f"no tokenizer at {path}, fetch the navid weights")
    from transformers import AutoTokenizer

    variant = VARIANTS[name]
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
    conversation = importlib.import_module(f"{variant.package}.conversation")
    mm_utils = importlib.import_module(f"{variant.package}.mm_utils")
    prompt, _ = chat_prompt(conversation, variant.prompt, "walk past the sofa and stop at the door")
    tokens = mm_utils.tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    ids = splice(tokens, SpecialIds.from_tokenizer(tokenizer)).tolist()
    image = ids.index(IMAGE_TOKEN_INDEX)
    assert ids.count(IMAGE_TOKEN_INDEX) == 1
    assert ids[0] == tokenizer.bos_token_id
    assert ids[image - 2 : image] == [32000, 32005]
    assert ids[image + 1 : image + 5] == [32001, 32002, 32003, 32004]
    text = tokenizer.decode([i for i in ids if i >= 0])
    assert text.startswith("<s>")
    assert _SYSTEM in text
    assert text.endswith("ASSISTANT:")
    assert "'walk past the sofa and stop at the door'" in text
