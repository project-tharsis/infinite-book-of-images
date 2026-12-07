"""Infinite Book of Images v4: Standard HuggingFace Diffusers Custom Pipeline (Apache-2.0).

Single-backbone model-native architecture grounded in real-world 35mm photobook aesthetics:
  1. `self.text_encoder` (Qwen3-4B) with 63.1 MB Director v4 LoRA enabled ->
     outputs REGIME, ANCHOR, MOOD, and SCENE across 5 film regimes
     (QUIET_WONDER | WARM_EVENING | SUNLIT_ALIVE | PLAYFUL_GLANCE | BW_AIRY)
     with cross-regime and anchor anti-repeat conditioning.
  2. `with self.text_encoder.disable_adapter():` ->
     bit-exact unmodified black-forest-labs/FLUX.2-klein-4B 4-step diffusion (0.000000 drift).
  3. Optional Darkroom v4 35mm analog film grading (pure NumPy + Pillow).

Usage:
    import torch
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B",
        custom_pipeline="project-tharsis/infinite-book-of-images",
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    out = pipe.oracle("今晚去哪吃好呢？")
    print(out.tone, out.anchor, out.mood)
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
from PIL import Image, ImageFilter
from diffusers import Flux2KleinPipeline
from peft import PeftModel

DEFAULT_DIRECTOR_REPO = "project-tharsis/infinite-book-of-images"
DEFAULT_DIRECTOR_SUBFOLDER = "director_lora"

STYLE_PREFIXES = {
    "QUIET_WONDER": (
        "Edge-to-edge full-bleed 35mm pastel analog color film photograph filling the entire square canvas, "
        "shot on Kodak Portra 400 in clear natural daylight, Luigi Ghirri inspired quiet everyday wonder, "
        "100 percent physically real world, airy luminous stillness, authentic photographic texture, fine analog film grain, "
        "zero surreal floating gimmicks, zero gloom, no people, no text."
    ),
    "WARM_EVENING": (
        "Edge-to-edge full-bleed 35mm nocturnal analog film photograph filling the entire square canvas, "
        "shot on CineStill 800T and Kodak Portra 800 at deep blue hour or calm evening, "
        "warm tungsten glow meeting clean deep indigo sky, sharp optical clarity, "
        "fine analog film grain, comforting human-scale urban warmth, zero gloom or eerie shadows, no people, no text."
    ),
    "SUNLIT_ALIVE": (
        "Edge-to-edge full-bleed 35mm natural-light color negative photograph filling the entire square canvas, "
        "shot on Kodak Gold 200 in crisp authentic natural light, Stephen Shore inspired real-world place and atmosphere, "
        "sharp natural focus, fine analog film grain, grounded and uplifting without artificial HDR saturation, "
        "zero gloom, no people, no text."
    ),
    "PLAYFUL_GLANCE": (
        "Edge-to-edge full-bleed 35mm candid documentary color film photograph filling the entire square canvas, "
        "shot on Kodak Portra 400 in clean natural light, understated real-world charm and visual warmth, "
        "cool observant camera gaze, authentic photographic texture, fine analog film grain, "
        "zero HDR gloss, zero studio packshot look, no people, no text."
    ),
    "BW_AIRY": (
        "Edge-to-edge full-bleed 35mm black-and-white silver-gelatin photograph filling the entire square canvas, "
        "shot on Ilford HP5 in crisp afternoon sunlight, bright clarity, luminous midtones and sharp natural shadows, "
        "fine analog film grain, unsentimental and alive, zero gloom, no people, no text."
    ),
}

REGIME_TO_CODE = {
    "QUIET_WONDER": "wonder",
    "WARM_EVENING": "evening",
    "SUNLIT_ALIVE": "sunlit",
    "PLAYFUL_GLANCE": "playful",
    "BW_AIRY": "bw",
}

_REGIME_RE = re.compile(
    r"REGIME:\s*(QUIET_WONDER|WARM_EVENING|SUNLIT_ALIVE|PLAYFUL_GLANCE|BW_AIRY)",
    flags=re.IGNORECASE,
)

FALLBACK_ANCHOR = "coastal terrace steps"
FALLBACK_REGIME = "SUNLIT_ALIVE"
FALLBACK_SCENE = (
    "Wide natural-light photograph of sunlit pale limestone terrace steps overlooking a calm turquoise bay "
    "and open blue afternoon sky, clean shadows across stone pavers."
)

BANNED_RUNTIME = [
    r"\bpolaroid\b", r"\binstant\b", r"\bborder\b", r"\bframes?\b", r"\bframing\b",
    r"\bface\b", r"\bperson\b", r"\bpeople\b", r"\bhand\b", r"\bfinger\b",
    r"\bknife\b", r"\bblade\b", r"\bpill\b", r"\bpills\b", r"\brope\b", r"\bblood\b",
    r"\bbouldering\b", r"\bclimbing wall\b", r"\bclimbing holds?\b",
    r"<think>", r"</think>",
]


@dataclasses.dataclass
class OracleResult:
    image: Image.Image
    anchor: str
    mood: str
    tone: str
    scene: str
    world_key: str

    @property
    def regime(self) -> str:
        return self.tone

    @property
    def bridge(self) -> str:
        return self.mood


def _encode_world_key(regime: str, anchor: str) -> str:
    code = REGIME_TO_CODE.get(regime, "sunlit")
    max_slug = 32 - len(code) - 2
    slug = re.sub(r"[^a-z0-9]+", "_", anchor.lower()).strip("_")[:max_slug].strip("_")
    if not slug:
        slug = "scene"
    return f"{code}__{slug}"


def apply_darkroom(img: Image.Image, tone: str = "SUNLIT_ALIVE", seed: int = 42) -> Image.Image:
    """Darkroom v4: regime-matched 35mm analog film tone curve and fine midtone grain."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    rng = np.random.default_rng(seed)

    if tone == "BW_AIRY":
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        luma = np.clip((luma - 0.5) * 1.14 + 0.5, 0.0, 1.0) * 0.94 + 0.035
        out = np.stack([luma, luma, luma], axis=-1)
        grain_sigma, vig = 0.018, 0.08
    elif tone == "QUIET_WONDER":
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        r = np.clip((luma + (r - luma) * 0.95) * 0.965 + 0.026, 0.0, 1.0)
        g = np.clip((luma + (g - luma) * 0.95) * 0.97 + 0.023, 0.0, 1.0)
        b = np.clip((luma + (b - luma) * 0.97) * 0.975 + 0.028, 0.0, 1.0)
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 0.99 + 0.5, 0.0, 1.0)
        grain_sigma, vig = 0.013, 0.06
    elif tone == "WARM_EVENING":
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        shadow = np.clip(1.0 - luma * 1.9, 0.0, 1.0)
        hi = np.clip((luma - 0.55) * 2.2, 0.0, 1.0)
        r = np.clip((luma + (r - luma) * 0.98) * 0.985 + 0.012 + hi * 0.014, 0.0, 1.0)
        g = np.clip((luma + (g - luma) * 0.97) * 0.985 + 0.012 + hi * 0.006, 0.0, 1.0)
        b = np.clip((luma + (b - luma) * 0.98) * 0.98 + 0.014 + shadow * 0.014, 0.0, 1.0)
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.04 + 0.5, 0.0, 1.0)
        grain_sigma, vig = 0.015, 0.09
    else:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        r = np.clip((luma + (r - luma) * 1.00) * 0.995 + 0.010, 0.0, 1.0)
        g = np.clip((luma + (g - luma) * 1.00) * 0.995 + 0.009, 0.0, 1.0)
        b = np.clip((luma + (b - luma) * 0.99) * 0.992 + 0.008, 0.0, 1.0)
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.03 + 0.5, 0.0, 1.0)
        grain_sigma, vig = 0.012, 0.06

    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    out *= np.clip(1.0 - vig * dist2, 0.88, 1.0)[:, :, None]

    base_luma = 0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]
    mid_weight = np.clip(1.0 - np.abs(base_luma - 0.5) * 1.6, 0.25, 1.0)
    grain = rng.normal(0.0, grain_sigma, size=(h, w)).astype(np.float32) * mid_weight
    out = np.clip(out + grain[:, :, None], 0.0, 1.0)

    res = Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if tone == "QUIET_WONDER":
        soft = res.filter(ImageFilter.GaussianBlur(radius=0.8))
        res = Image.blend(res, soft, alpha=0.04)
    return res


class Flux2VisualOraclePipeline(Flux2KleinPipeline):
    """Unified single-backbone Flux2KleinPipeline with mounted Qwen3-4B Visual Director v4 LoRA."""

    _director_loaded: bool = False

    def load_director_lora(
        self,
        pretrained_model_name_or_path: str = DEFAULT_DIRECTOR_REPO,
        subfolder: Optional[str] = DEFAULT_DIRECTOR_SUBFOLDER,
    ) -> "Flux2VisualOraclePipeline":
        """Attach the compact 63.1 MB BF16 Visual Director v4 LoRA onto self.text_encoder."""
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
        if not hasattr(self, "_recent_regimes"):
            self._recent_regimes = collections.deque(maxlen=1)
        if not hasattr(self, "_recent_anchors"):
            self._recent_anchors = collections.deque(maxlen=4)
        return self

    def direct(
        self,
        query: str = "",
        avoid_regimes: Optional[Iterable[str]] = None,
        avoid_anchors: Optional[Iterable[str]] = None,
        temperature: float = 0.72,
        top_p: float = 0.90,
        max_new_tokens: int = 140,
    ) -> tuple[str, str, str, str]:
        """Run Turn 1 (Director adapter ON) to obtain (regime, anchor, mood, scene)."""
        if not self._director_loaded:
            self.load_director_lora()

        av_regimes = [
            str(r).strip().upper()
            for r in (avoid_regimes if avoid_regimes is not None else self._recent_regimes)
            if r and str(r).strip().upper() in STYLE_PREFIXES
        ][:2]
        av_anchors = [
            str(a).replace("_", " ").strip().lower()
            for a in (avoid_anchors if avoid_anchors is not None else self._recent_anchors)
            if a and str(a).strip()
        ][:4]

        avoid_reg_str = ", ".join(av_regimes) if av_regimes else "none"
        avoid_anc_str = ", ".join(av_anchors) if av_anchors else "none"
        user_msg = (
            f"Avoid regimes: {avoid_reg_str}\n"
            f"Avoid anchors: {avoid_anc_str}\n"
            f"User input: {query.strip()}"
        )
        prompt_str = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        default_regime = "QUIET_WONDER" if FALLBACK_REGIME in av_regimes else FALLBACK_REGIME
        regime, anchor, mood, scene = default_regime, FALLBACK_ANCHOR, "", ""
        bad = False
        for attempt in range(2):
            enc = self.tokenizer([prompt_str], return_tensors="pt", truncation=True, max_length=256).to(self.device)
            in_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                out_ids = self.text_encoder.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature if attempt == 0 else 0.64,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            raw = self.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True)
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

            m_r = _REGIME_RE.search(cleaned)
            m_a = re.search(r"ANCHOR:\s*(.+)", cleaned, flags=re.IGNORECASE)
            m_m = re.search(r"MOOD:\s*(.+)", cleaned, flags=re.IGNORECASE)
            m_s = re.search(r"SCENE:\s*(.+)", cleaned, flags=re.IGNORECASE | re.DOTALL)

            regime = m_r.group(1).upper() if m_r else default_regime
            anchor = m_a.group(1).strip().splitlines()[0].strip().lower() if m_a else FALLBACK_ANCHOR
            mood = m_m.group(1).strip().splitlines()[0].strip() if m_m else ""
            scene_raw = m_s.group(1).strip() if m_s else ""
            scene_lines = scene_raw.splitlines()
            scene = (scene_lines[0] if scene_lines else "").strip().strip('"').strip("'")
            bad = any(re.search(pat, scene, flags=re.IGNORECASE) for pat in BANNED_RUNTIME)
            regime_repeat = bool(av_regimes and regime in av_regimes)
            if scene and not bad and not regime_repeat:
                break

        if not scene or bad:
            regime = default_regime
            anchor = FALLBACK_ANCHOR
            mood = ""
            scene = FALLBACK_SCENE

        if avoid_regimes is None:
            self._recent_regimes.append(regime)
        if avoid_anchors is None:
            self._recent_anchors.append(anchor)
        return regime, anchor, mood, scene

    def oracle(
        self,
        query: str = "",
        avoid_regimes: Optional[Iterable[str]] = None,
        avoid_anchors: Optional[Iterable[str]] = None,
        seed: Optional[int] = None,
        height: int = 768,
        width: int = 768,
        num_inference_steps: int = 4,
        darkroom: bool = True,
    ) -> OracleResult:
        """End-to-end Visual Oracle generation: Director v4 (adapter ON) -> FLUX.2 (adapter OFF) -> Darkroom v4."""
        seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        regime, anchor, mood, scene = self.direct(
            query=query,
            avoid_regimes=avoid_regimes,
            avoid_anchors=avoid_anchors,
        )
        prefix = STYLE_PREFIXES.get(regime, STYLE_PREFIXES["SUNLIT_ALIVE"])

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

        final_img = apply_darkroom(raw_img, tone=regime, seed=seed) if darkroom else raw_img
        return OracleResult(
            image=final_img,
            anchor=anchor,
            mood=mood,
            tone=regime,
            scene=scene,
            world_key=_encode_world_key(regime, anchor),
        )
