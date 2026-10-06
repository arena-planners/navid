"""NaVid and Uni-NaVid video VLN wrapper for the arena_planners bridge."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import os
import pathlib
import re
import time
import types

import numpy as np
import torch
from arena_planners.sdk import Step, load_manifest, main_loop

_DIR = pathlib.Path(__file__).parent
_MODEL = _DIR / "model"
_EVA = _MODEL / "eva_vit_g.pth"
_FETCH_HINT = "run `arena feature planners add navid` (or `python -m arena_planners fetch navid`)"

STOP = "stop"
COMMANDS = ("forward", "left", "right")
FALLBACK = "forward"

IMAGE_TOKEN_INDEX = -200
IMAGE_TOKEN = "<image>"
SPECIAL_TOKENS = (
    "<video_special>",
    "</video_special>",
    "<image_special>",
    "</image_special>",
    "[Navigation]",
    "<image_sep>",
)

_TASK = (
    "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations "
    "and an image of the current observation <image>. Your assigned task is: '{}'. "
)
NAVID_PROMPT = _TASK + (
    "Analyze this series of images to decide your next move, which could involve turning left or right by a specific "
    "degree or moving forward a certain distance."
)
UNINAVID_PROMPT = _TASK + (
    "Analyze this series of images to determine your next four actions. The predicted action should be one of the "
    "following: forward, left, right, or stop."
)

_NAVID_UNITS = (("forward", 25.0), ("left", 30.0), ("right", 30.0))
_NAVID_MAX_REPEAT = 3
_UNINAVID_EXECUTE = 2
_NUMBER = re.compile(r"-?\d+")

_log = logging.getLogger("navid")


@dataclasses.dataclass(frozen=True)
class Variant:
    """One released checkpoint and the inference recipe of its upstream VLN-CE agent."""

    name: str
    package: str
    model_dir: str
    prompt: str
    keep_history: bool
    temperature: float = 0.2
    max_new_tokens: int = 1024


VARIANTS: dict[str, Variant] = {
    "navid": Variant(
        name="navid",
        package="navid",
        model_dir="navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split",
        prompt=NAVID_PROMPT,
        keep_history=True,
    ),
    "uninavid": Variant(
        name="uninavid",
        package="uninavid",
        model_dir="uninavid-7b-full-224-video-fps-1-grid-2",
        prompt=UNINAVID_PROMPT,
        keep_history=False,
    ),
}


def variant_from_config(config: dict) -> Variant:
    name = str(config.get("variant", "navid"))
    if name not in VARIANTS:
        raise ValueError(f"navid: variant {name!r} unknown, expected one of {sorted(VARIANTS)}")
    return VARIANTS[name]


def parse_navid(output: str) -> list[str]:
    """Upstream's `extract_result` on the output minus its last character, expanded into queued primitives."""
    text = output[:-1]
    if STOP in text:
        return [STOP]
    for command, unit in _NAVID_UNITS:
        if command in text:
            match = _NUMBER.search(text)
            if match is None:
                return []
            return [command] * min(_NAVID_MAX_REPEAT, int(float(match.group()) / unit))
    return []


def parse_uninavid(output: str) -> list[str]:
    """The first two of the predicted words, cut at the first word outside forward, left, right and stop."""
    actions: list[str] = []
    for word in output.split():
        action = word.strip(".,")
        if action != STOP and action not in COMMANDS:
            _log.warning("navid: uninavid word %r outside the action set in %r", word, output)
            break
        actions.append(action)
        if len(actions) == _UNINAVID_EXECUTE:
            break
    return actions


PARSERS = {"navid": parse_navid, "uninavid": parse_uninavid}


@dataclasses.dataclass(frozen=True)
class SpecialIds:
    """Token ids of the navigation markers, each a 1-D tensor without the BOS token."""

    video_start: torch.Tensor
    video_end: torch.Tensor
    image_start: torch.Tensor
    image_end: torch.Tensor
    navigation: torch.Tensor
    image_sep: torch.Tensor

    @classmethod
    def from_tokenizer(cls, tokenizer) -> SpecialIds:
        ids = [tokenizer(token, return_tensors="pt").input_ids[0][1:] for token in SPECIAL_TOKENS]
        return cls(*ids)


def splice(token_prompt: torch.Tensor, special: SpecialIds) -> torch.Tensor:
    """Wrap each image placeholder in the video, image and navigation markers of upstream's `predict_inference`."""
    pieces: list[torch.Tensor] = []
    rest = token_prompt
    indices = torch.where(rest == IMAGE_TOKEN_INDEX)[0]
    while indices.numel() > 0:
        idx = int(indices[0])
        pieces += [
            rest[:idx],
            special.video_start,
            special.image_sep,
            rest[idx : idx + 1],
            special.video_end,
            special.image_start,
            special.image_end,
            special.navigation,
        ]
        rest = rest[idx + 1 :]
        indices = torch.where(rest == IMAGE_TOKEN_INDEX)[0]
    if rest.numel() > 0:
        pieces.append(rest)
    return torch.cat(pieces)


def chat_prompt(conversation: types.ModuleType, template: str, instruction: str) -> tuple[str, str]:
    """The vicuna_v1 chat prompt and the bare question the model's `update_prompt` receives."""
    navigation = template.format(instruction)
    question = navigation.replace(IMAGE_TOKEN, "").replace("\n", "")
    conv = conversation.conv_templates["vicuna_v1"].copy()
    conv.append_message(conv.roles[0], IMAGE_TOKEN + "\n" + navigation.replace(IMAGE_TOKEN, ""))
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt(), question


def stop_string(conversation: types.ModuleType) -> str:
    conv = conversation.conv_templates["vicuna_v1"]
    return conv.sep if conv.sep_style != conversation.SeparatorStyle.TWO else conv.sep2


class Episode:
    """Frames not yet shown to the model, queued primitives and the STOP latch of one episode."""

    def __init__(self, instruction: str = "", signal: str = "") -> None:
        self.instruction = instruction
        self.signal = signal
        self.frames: list[np.ndarray] = []
        self.seen = 0
        self.queue: list[str] = []
        self.stopped = False

    def latched(self) -> Step:
        return Step(signal=self.signal) if self.signal else Step()

    def observe(self, frame: np.ndarray) -> Step | None:
        """Record the frame, then the next queued step, or None when the model has to decide."""
        self.frames.append(frame)
        self.seen += 1
        return self._pop() if self.queue else None

    def take_frames(self) -> list[np.ndarray]:
        """Frames recorded since the last call, in order."""
        frames, self.frames = self.frames, []
        return frames

    def decide(self, actions: list[str]) -> Step:
        """Queue the parsed actions, one forward primitive when there are none, and execute the first."""
        if not actions:
            _log.warning("navid: no executable action in the model output, moving forward one primitive")
        self.queue = list(actions) or [FALLBACK]
        return self._pop()

    def _pop(self) -> Step:
        action = self.queue.pop(0)
        if action == STOP:
            self.stopped = True
            self.queue.clear()
            return self.latched()
        return Step(command=action)


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def model_files(variant: Variant) -> tuple[pathlib.Path, pathlib.Path]:
    """Checkpoint directory and EVA-ViT-g weights of `variant`, raising when either is missing."""
    model_dir = _MODEL / variant.model_dir
    for path in (model_dir / "config.json", model_dir / "pytorch_model.bin.index.json", _EVA):
        if not path.is_file():
            raise FileNotFoundError(f"navid: {variant.name} weights missing at {path}, {_FETCH_HINT}")
    return model_dir, _EVA


class Model:
    """A loaded checkpoint with its tokenizer, image processor and per-episode vision state."""

    def __init__(self, variant: Variant, device: torch.device) -> None:
        from transformers import AutoTokenizer

        self.variant = variant
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.conversation = importlib.import_module(f"{variant.package}.conversation")
        self.mm_utils = importlib.import_module(f"{variant.package}.mm_utils")
        language_model = importlib.import_module(f"{variant.package}.model").LlavaLlamaAttForCausalLM

        model_dir, eva = model_files(variant)
        config = language_model.config_class.from_pretrained(model_dir)
        config.mm_vision_tower = str(eva)
        config.image_processor = str(_DIR / variant.package / "processor" / "clip-patch14-224")
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
        model = language_model.from_pretrained(model_dir, config=config, low_cpu_mem_usage=True, torch_dtype=self.dtype)
        model.resize_token_embeddings(len(self.tokenizer))
        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=self.dtype)
        model.config.model_path = str(model_dir)
        if variant.keep_history:
            model.get_model().initialize_attention_modules(model.config, for_eval=True)
        self.model = model.to(device).eval()
        self.image_processor = vision_tower.image_processor
        self.special = SpecialIds.from_tokenizer(self.tokenizer)
        self.stop_str = stop_string(self.conversation)
        self.pixels: torch.Tensor | None = None
        self.reset()

    def reset(self) -> None:
        self.pixels = None
        if not self.variant.keep_history:
            self.model.config.run_type = "eval"
            self.model.get_model().initialize_online_inference_nav_feat_cache()

    def input_ids(self, instruction: str) -> tuple[torch.Tensor, str]:
        """Spliced prompt ids `(1, L)` on the model device and the question for `update_prompt`."""
        prompt, question = chat_prompt(self.conversation, self.variant.prompt, instruction)
        tokens = self.mm_utils.tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        return splice(tokens, self.special).unsqueeze(0).to(self.device), question

    def images(self, frames: list[np.ndarray]) -> list[torch.Tensor]:
        """Pixel batch for `generate`: the whole episode for NaVid, only `frames` for Uni-NaVid."""
        batch = self.image_processor.preprocess(np.asarray(frames), return_tensors="pt")["pixel_values"]
        batch = batch.to(device=self.device, dtype=self.dtype)
        if not self.variant.keep_history:
            self.model.get_model().new_frames = len(frames)
            return [batch]
        self.pixels = batch if self.pixels is None else torch.cat((self.pixels, batch), dim=0)
        return [self.pixels]

    @torch.inference_mode()
    def generate(self, frames: list[np.ndarray], instruction: str) -> str:
        """Decoded model answer for the new `frames` of the episode and its instruction."""
        input_ids, question = self.input_ids(instruction)
        stopping = self.mm_utils.KeywordsStoppingCriteria([self.stop_str], self.tokenizer, input_ids)
        images = self.images(frames)
        self.model.update_prompt([[question]])
        output_ids = self.model.generate(
            input_ids,
            images=images,
            do_sample=True,
            temperature=self.variant.temperature,
            max_new_tokens=self.variant.max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping],
        )
        start = input_ids.shape[1]
        outputs = self.tokenizer.batch_decode(output_ids[:, start:], skip_special_tokens=True)[0].strip()
        return outputs.removesuffix(self.stop_str).strip()


class Navid:
    """Bridge-facing planner: one model call whenever the action queue runs dry."""

    def __init__(self, model: Model, seed: int) -> None:
        self.model = model
        self.parse = PARSERS[model.variant.name]
        self.seed = seed
        self.episode = Episode()
        self.last_output = ""
        self.last_latency_s = 0.0
        self._warned: set[str] = set()

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _log.warning(msg)

    def reset(self, initial_state: dict | None) -> None:
        state = initial_state or {}
        self.episode = Episode(str(state.get("instruction", "")).strip(), str(state.get("signal", "")))
        self.model.reset()
        torch.manual_seed(self.seed)
        if initial_state is not None and not self.episode.instruction:
            self._warn_once("empty", "navid: no instruction for this episode, standing still")

    def step(self, features: dict) -> Step:
        episode = self.episode
        if episode.stopped:
            return episode.latched()
        if not episode.instruction:
            return Step()
        rgb = features.get("rgb")
        if rgb is None or np.asarray(rgb).ndim != 3:
            self._warn_once("rgb", "navid: rgb missing, standing still")
            return Step()
        queued = episode.observe(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
        if queued is not None:
            return queued
        start = time.perf_counter()
        self.last_output = self.model.generate(episode.take_frames(), episode.instruction)
        self.last_latency_s = time.perf_counter() - start
        _log.info("navid: %r after %d frames in %.2f s", self.last_output, episode.seen, self.last_latency_s)
        return episode.decide(self.parse(self.last_output))


_planner: Navid | None = None


def on_init(config: dict) -> None:
    global _planner
    variant = variant_from_config(config)
    device = select_device(str(config.get("device", "auto")))
    _planner = Navid(Model(variant, device), int(config.get("seed", 0)))
    _log.warning("navid: %s loaded on %s", variant.name, device)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
