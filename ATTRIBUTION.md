# Attribution

## Code

`navid/` is the inference part of the `navid` package of NaVid-VLN-CE, commit ce2f804 (2025-10-15),
https://github.com/jzhzhang/NaVid-VLN-CE (MIT). `uninavid/` is the inference part of the `uninavid` package of
Uni-NaVid, commit 79ef5ea (2025-12-16), https://github.com/jzhzhang/Uni-NaVid (MIT). Both are forks of LLaMA-VID
(https://github.com/dvlab-research/LLaMA-VID) and LLaVA (https://github.com/haotian-liu/LLaVA, Apache-2.0, the
license headers stay in the files), and their `eva_vit.py` builds on EVA (https://github.com/baaivision/EVA), BEiT,
timm and DeiT.

Vendored files: `__init__.py`, `constants.py`, `conversation.py`, `mm_utils.py`, `model/__init__.py`,
`model/navid_arch.py` or `model/uninavid_arch.py`, `model/language_model/`, `model/multimodal_encoder/`,
`model/multimodal_projector/builder.py` and `processor/clip-patch14-224/`. Left out: `model/builder.py`, `train/`
and the 336 px processor. Changes against upstream:

- `model/language_model/llava_navid.py` and `llava_llama_vid.py` no longer register the `llava` model type with
  `AutoConfig` and `AutoModelForCausalLM`. Both packages registered the same name, which fails on the second import,
  and the planner instantiates `LlavaLlamaAttForCausalLM` directly. `llava_llama_vid.py` also no longer prints and sets
  `WANDB_MODE`.
- `model/multimodal_encoder/eva_vit.py` loads the EVA-ViT-g state dict with `torch.load(..., weights_only=True)`.

`planner.py` ports, from `agent_navid.py` and `agent_uninavid.py` of NaVid-VLN-CE:

- the prompt templates, the vicuna_v1 conversation, the special-token splicing of `predict_inference` and the decoding
  of its answer.
- `process_images`: NaVid caches the preprocessed frames of the episode and passes all of them every call, Uni-NaVid
  passes only the frames since the last call, sets `new_frames` and resets the online feature cache
  (`run_type = "eval"`, `initialize_online_inference_nav_feat_cache`) per episode.
- `extract_result` and the action queue of `act`: NaVid queues `min(3, n // 25)` forward or `min(3, n // 30)` turn
  primitives, Uni-NaVid the first two predicted actions. Where upstream draws a random action (no parsable answer) or
  raises (an unknown Uni-NaVid word), the planner moves one primitive forward or cuts the answer at that word.
- `load_pretrained_model` of `model/builder.py` for the `navid`/`vid` branch, with the vision tower and image
  processor paths of the checkpoint configs (`./model_zoo/eva_vit_g.pth`, `./navid/processor/clip-patch14-224`,
  relative to upstream's working directory) rewritten to absolute paths, and the model placed with `.to(device)`
  instead of `device_map="auto"`.

## Weights

- NaVid, https://huggingface.co/Jzzhang/NaVid revision 1f96dbd,
  `navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split/`, CC BY-NC-4.0.
- Uni-NaVid, https://huggingface.co/Jzzhang/Uni-NaVid revision 0437222, `uninavid-7b-full-224-video-fps-1-grid-2/`,
  no license stated on the model repository.
- EVA-ViT-g, `eva_vit_g.pth` of Salesforce LAVIS (BLIP-2),
  https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth, sha256
  99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f (identical to the Hugging Face mirror
  Jserw/eva_vit_g).

Cite:

```bibtex
@article{zhang2024navid,
  title={NaVid: Video-based VLM Plans the Next Step for Vision-and-Language Navigation},
  author={Zhang, Jiazhao and Wang, Kunyu and Xu, Rongtao and Zhou, Gengze and Hong, Yicong and Fang, Xiaomeng and Wu, Qi and Zhang, Zhizheng and Wang, He},
  journal={Robotics: Science and Systems},
  year={2024}
}

@article{zhang2024uni,
  title={Uni-NaVid: A Video-based Vision-Language-Action Model for Unifying Embodied Navigation Tasks},
  author={Zhang, Jiazhao and Wang, Kunyu and Wang, Shaoan and Li, Minghan and Liu, Haoran and Wei, Songlin and Wang, Zhongyuan and Zhang, Zhizheng and Wang, He},
  journal={Robotics: Science and Systems},
  year={2025}
}
```

## NaVid-VLN-CE and Uni-NaVid license

Both repositories carry the same text.

```
MIT License

Copyright (c) 2023 EPIC Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
