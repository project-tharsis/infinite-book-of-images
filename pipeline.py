"""Infinite Book of Images v3: Standard HuggingFace Diffusers Custom Pipeline (Apache-2.0).

Single-backbone model-native architecture with zero hardcoded world tables or mood regex:
  1. `self.text_encoder` (Qwen3-4B) with 63 MB Director v3 Spatial Photobook LoRA enabled ->
     outputs ANCHOR, BRIDGE, TONE (COLOR_WIT | COLOR_WARM | BW_AIRY), and SCENE.
  2. `with self.text_encoder.disable_adapter():` ->
     bit-exact unmodified black-forest-labs/FLUX.2-klein-4B 4-step diffusion (0.000000 drift).
  3. Optional 35mm darkroom finish (pure NumPy grain + tone curve).

Usage:
    import torch
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B",
        custom_pipeline="project-tharsis/infinite-book-of-images",
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    out = pipe.oracle("今天下雨了")
    out.image.save("answer.jpg")
"""

from __future__ import annotations

import collections
import dataclasses
import os
import random
import re
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from peft import PeftModel

DEFAULT_DIRECTOR_REPO = "project-tharsis/infinite-book-of-images"
DEFAULT_DIRECTOR_SUBFOLDER = "director_lora"

STYLE_PREFIXES = {
    "COLOR_WIT": (
        "Edge-to-edge full-bleed 35mm architectural and environmental documentary photograph filling the entire square canvas, "
        "Luigi Ghirri and Stephen Shore color negative film aesthetic, shot on Kodak Portra 400 in crisp natural daylight, "
        "wide or medium real-world spatial scale, deep focus front-to-back, zero bokeh, fine analog film grain, "
        "unsentimental photobook print, zero studio tabletop look, no people, no text."
    ),
    "COLOR_WARM": (
        "Edge-to-edge full-bleed 35mm architectural and coastal daylight photograph filling the entire square canvas, "
        "David Hockney and Luigi Ghirri warm late-afternoon color negative aesthetic, shot on Kodak Gold 200 in clean natural sunlight, "
        "wide open airy spatial scale, deep focus front-to-back, zero bokeh, zero haze or lens flare, fine analog film grain, "
        "calm unsentimental photobook print, zero gloom, no people, no text."
    ),
    "BW_AIRY": (
        "Edge-to-edge full-bleed 35mm black-and-white silver-gelatin architectural photograph filling the entire square canvas, "
        "shot on Ilford HP5 in crisp afternoon sunlight, wide or medium geometric architectural perspective, "
        "deep focus front-to-back, zero bokeh, luminous midtones and crisp shadows, fine analog film grain, "
        "airy photobook print, zero gloom, no people, no text."
    ),
}

FALLBACK_SCENE = (
    "Wide airy daylight photograph of pale coastal concrete terrace steps leading down toward a calm turquoise ocean "
    "and open pastel sky under warm late-afternoon sunlight."
)

BANNED_RUNTIME = [
    r"\bpolaroid\b", r"\binstant\b", r"\bborder\b",
    r"\bface\b", r"\bperson\b", r"\bpeople\b", r"\bhand\b", r"\bfinger\b",
    r"\bknife\b", r"\bblade\b", r"\bpill\b", r"\bpills\b", r"\brope\b", r"\bblood\b",
    r"<think>", r"</think>",
]


@dataclasses.dataclass
class OracleResult:
    image: Image.Image
    anchor: str
    bridge: str
    tone: str
    scene: str
    world_key: str


def apply_darkroom(img: Image.Image, tone: str = "COLOR_WIT", seed: int = 42) -> Image.Image:
    """Lightweight 35mm analog film tone curve and fine grain."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    rng = np.random.default_rng(seed)

    if tone == "BW_AIRY":
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        luma = np.clip((luma - 0.5) * 1.14 + 0.5, 0.0, 1.0) * 0.94 + 0.035
        out = np.stack([luma, luma, luma], axis=-1)
        grain_sigma = 0.018
    elif tone == "COLOR_WARM":
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        r = np.clip((luma + (r - luma) * 0.96) * 0.99 + 0.020, 0.0, 1.0)
        g = np.clip((luma + (g - luma) * 0.95) * 0.985 + 0.015, 0.0, 1.0)
        b = np.clip((luma + (b - luma) * 0.92) * 0.960 + 0.010, 0.0, 1.0)
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.02 + 0.5, 0.0, 1.0)
        grain_sigma = 0.013
    else:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        shadow = np.clip(1.0 - luma * 1.8, 0.0, 1.0)
        r = (luma + (r - luma) * 0.95) * 0.975 + 0.014
        g = (luma + (g - luma) * 0.95) * 0.978 + 0.016 + shadow * 0.005
        b = (luma + (b - luma) * 0.94) * 0.972 + 0.015 + shadow * 0.004
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.04 + 0.5, 0.0, 1.0)
        grain_sigma = 0.014

    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    out *= np.clip(1.0 - 0.07 * dist2, 0.90, 1.0)[:, :, None]
    grain = rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
    out = np.clip(out + grain, 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _slugify_anchor(anchor: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", anchor.lower()).strip("_")[:32]
    return slug if len(slug) >= 2 else "visual_anchor"


class Flux2VisualOraclePipeline(Flux2KleinPipeline):
    """Diffusers custom pipeline mounting the Visual Director v3 LoRA directly onto FLUX.2-klein-4B."""

    _director_loaded: bool = False

    def load_director_lora(
        self,
        pretrained_model_name_or_path: str = DEFAULT_DIRECTOR_REPO,
        subfolder: Optional[str] = DEFAULT_DIRECTOR_SUBFOLDER,
    ) -> "Flux2VisualOraclePipeline":
        """Attach the compact Director v3 LoRA directly onto self.text_encoder."""
        if self._director_loaded:
            return self
        if os.path.isdir(pretrained_model_name_or_path):
            self.text_encoder = PeftModel.from_pretrained(self.text_encoder, pretrained_model_name_or_path)
        else:
            kwargs = {"subfolder": subfolder} if subfolder else {}
            self.text_encoder = PeftModel.from_pretrained(
                self.text_encoder, pretrained_model_name_or_path, **kwargs
            )
        self.text_encoder.eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self._director_loaded = True
        if not hasattr(self, "_recent_anchors"):
            self._recent_anchors = collections.deque(maxlen=4)
        return self

    def direct(
        self,
        query: str = "",
        avoid_anchors: Optional[Iterable[str]] = None,
        temperature: float = 0.72,
        top_p: float = 0.90,
        max_new_tokens: int = 140,
    ) -> tuple[str, str, str, str]:
        """Run Turn 1 (Director adapter ON) to obtain (anchor, bridge, tone, scene)."""
        if not self._director_loaded:
            self.load_director_lora()

        avoids = [
            a.replace("_", " ").strip()
            for a in (avoid_anchors if avoid_anchors is not None else self._recent_anchors)
            if a and str(a).strip()
        ][:4]
        avoid_str = ", ".join(avoids) if avoids else "none"
        user_msg = f"Avoid anchors: {avoid_str}\nUser input: {query.strip()}"
        prompt_str = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        anchor, bridge, tone, scene = "seaside terrace", "", "COLOR_WIT", ""
        bad = False
        for attempt in range(2):
            enc = self.tokenizer([prompt_str], return_tensors="pt", truncation=True, max_length=256).to(self.device)
            in_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                out_ids = self.text_encoder.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature if attempt == 0 else 0.62,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            raw = self.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True)
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

            m_a = re.search(r"ANCHOR:\s*(.+)", cleaned, flags=re.IGNORECASE)
            m_b = re.search(r"BRIDGE:\s*(.+)", cleaned, flags=re.IGNORECASE)
            m_t = re.search(r"TONE:\s*(COLOR_WIT|COLOR_WARM|BW_AIRY)", cleaned, flags=re.IGNORECASE)
            m_s = re.search(r"SCENE:\s*(.+)", cleaned, flags=re.IGNORECASE | re.DOTALL)

            anchor = m_a.group(1).strip().splitlines()[0].strip().lower() if m_a else "seaside terrace"
            bridge = m_b.group(1).strip().splitlines()[0].strip() if m_b else ""
            tone = m_t.group(1).upper() if m_t else "COLOR_WIT"
            scene_raw = m_s.group(1).strip() if m_s else ""
            scene_lines = scene_raw.splitlines()
            scene = (scene_lines[0] if scene_lines else "").strip().strip('"').strip("'")
            bad = any(re.search(pat, scene, flags=re.IGNORECASE) for pat in BANNED_RUNTIME)
            if scene and not bad:
                break

        if not scene or bad:
            anchor = "seaside terrace"
            bridge = ""
            tone = "COLOR_WARM"
            scene = FALLBACK_SCENE

        if avoid_anchors is None:
            self._recent_anchors.append(anchor)
        return anchor, bridge, tone, scene

    def oracle(
        self,
        query: str = "",
        avoid_anchors: Optional[Iterable[str]] = None,
        seed: Optional[int] = None,
        height: int = 768,
        width: int = 768,
        num_inference_steps: int = 4,
        darkroom: bool = True,
    ) -> OracleResult:
        """End-to-end Visual Oracle generation: Director (adapter ON) -> FLUX.2 (adapter OFF) -> Darkroom."""
        seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        anchor, bridge, tone, scene = self.direct(query=query, avoid_anchors=avoid_anchors)
        prefix = STYLE_PREFIXES.get(tone, STYLE_PREFIXES["COLOR_WIT"])

        gen = torch.Generator(device=self.device).manual_seed(seed)
        with self.text_encoder.disable_adapter():
            raw_img = super().__call__(
                prompt=f"{prefix} {scene}",
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=1.0,
                generator=gen,
            ).images[0]

        final_img = apply_darkroom(raw_img, tone=tone, seed=seed) if darkroom else raw_img
        return OracleResult(
            image=final_img,
            anchor=anchor,
            bridge=bridge,
            tone=tone,
            scene=scene,
            world_key=_slugify_anchor(anchor),
        )
