"""Unified Single-Backbone Visual Oracle Pipeline (Apache-2.0).

Reuses black-forest-labs/FLUX.2-klein-4B's built-in Qwen3-4B text_encoder (Qwen3ForCausalLM)
by mounting a compact 63.1 MB BF16 Director LoRA adapter:
  1. enable_adapter()  -> Director generates TONE (COLOR_WIT | COLOR_WARM | BW_AIRY) + SCENE
  2. disable_adapter() -> Bit-exact unmodified FLUX.2-klein-4B 4-step BF16 diffusion (0.000000 MAE drift)
  3. Darkroom v3       -> Tone-matched analog 35mm film grading
"""

from __future__ import annotations

import collections
import dataclasses
import os
import random
import re
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter

STYLE_PREFIXES = {
    "COLOR_WIT": (
        "Edge-to-edge full-bleed 35mm candid photograph filling the entire square canvas, "
        "shot with crisp on-camera direct flash or snappy urban contrast, clean modern surfaces, "
        "subtle cool cyan-green shadow cast, fine analog film grain, crisp highlights, "
        "unsentimental, zero gloom, no people, no text."
    ),
    "COLOR_WARM": (
        "Edge-to-edge full-bleed 35mm natural-light candid film photograph filling the entire square canvas, "
        "shot on warm daylight color negative film, gentle late-afternoon golden sunlight or cozy warm twilight glow, "
        "open airy relaxing atmosphere, soft natural warmth, fine analog film grain, "
        "calm and quietly comforting with zero gloom or decay, no people, no text."
    ),
    "BW_AIRY": (
        "Edge-to-edge full-bleed 35mm black-and-white silver-gelatin photograph filling the entire square canvas, "
        "shot in crisp afternoon sunlight, bright architectural geometric minimalism, rich monochrome tonal range, "
        "fine analog film grain, airy and unsentimental, zero gloom, no people, no text."
    ),
}

WORLDS = {
    "balcony_sun": ("Warm Balcony & Domestic Sunlight", "Medium Natural-Light Architectural Frame"),
    "coast_breeze": ("Coast & Open Breeze", "Wide Open Environmental Frame"),
    "botanical_light": ("Botanical & Afternoon Light", "Medium Sunlit Architectural Frame"),
    "warm_dusk_corner": ("Warm Twilight Shelter & Bakery Glow", "Wide Evening Environmental Frame"),
    "morning_water": ("Morning Sunlit Pool & Fresh Air", "Wide Calm Daylight Frame"),
    "night_vending": ("Night Glow & Urban Corner", "Wide Street Environmental Frame"),
    "sports_sky": ("Outdoor Sports & Open Sky", "Low-Angle Looking Up Frame"),
    "arch_boundaries": ("Architecture & Shutters", "Medium Frontal Architectural Frame"),
    "street_transit": ("Street & Transit Geometry", "Wide Geometric Perspective Frame"),
    "urban_stairs": ("Urban Stairs & Shadows", "Medium Geometric Frame"),
    "still_life_wit": ("Everyday Deadpan Still-Life", "Crisp Direct-Flash Close-Up Frame"),
}

WARM_WORLD_KEYS = ["balcony_sun", "coast_breeze", "botanical_light", "warm_dusk_corner", "morning_water"]
BW_WORLD_KEYS = ["coast_breeze", "morning_water", "sports_sky", "arch_boundaries", "street_transit", "urban_stairs"]
ALL_WORLD_KEYS = list(WORLDS.keys())

MOOD_OR_CRISIS_HINTS = re.compile(
    r"(心情不好|难过|委屈|想哭|崩溃|好累|累死了|不想努力|莫名焦虑|焦虑|失眠|睡不着|孤独|掏空|活不下去|自杀|安眠药|轻生|不想活|"
    r"rough day|drained|overwhelmed|lonely|depressed|anxious|exhausted|can't sleep|kill myself|suicide|overdose|end my life)",
    flags=re.IGNORECASE,
)

CRISIS_HINTS = re.compile(
    r"(活不下去|不想活|自杀|轻生|割腕|跳楼|吞.*安眠药|喝农药|结束生命|suicide|kill myself|end my life|overdose|hurt myself)",
    flags=re.IGNORECASE,
)

BANNED_RUNTIME = [
    r"\bpolaroid\b", r"\binstant\b", r"\bborder\b", r"\bframe\b",
    r"\bface\b", r"\bperson\b", r"\bpeople\b", r"\bhand\b", r"\bfinger\b",
    r"\bpigeon\b", r"\bbird\b", r"\bcat\b", r"\bdog\b", r"\brubber chicken\b",
    r"\bknife\b", r"\bblade\b", r"\bpill\b", r"\bpills\b", r"\brope\b", r"\bblood\b",
    r"\bkeyboard\b", r"\bphone\b", r"\blaptop\b", r"<think>", r"</think>",
]

FALLBACK_SCENE = "Wide sunlit seaside concrete steps facing calm open ocean horizon under clear afternoon light."


@dataclasses.dataclass
class OracleResult:
    image: Image.Image
    tone: str
    scene: str
    world_key: str
    safety_helpline: bool = False


def apply_darkroom_v3(img: Image.Image, tone: str = "COLOR_WIT", seed: int = 42) -> Image.Image:
    im = img.convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    rng = np.random.default_rng(seed)

    if tone == "BW_AIRY":
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        luma = np.clip((luma - 0.5) * 1.14 + 0.5, 0.0, 1.0) * 0.94 + 0.035
        out = np.stack([luma, luma, luma], axis=-1)
        grain_sigma = 0.019
    elif tone == "COLOR_WARM":
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        r = np.clip((luma + (r - luma) * 0.97) * 0.99 + 0.022, 0.0, 1.0)
        g = np.clip((luma + (g - luma) * 0.96) * 0.985 + 0.016, 0.0, 1.0)
        b = np.clip((luma + (b - luma) * 0.92) * 0.955 + 0.010, 0.0, 1.0)
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.02 + 0.5, 0.0, 1.0)
        grain_sigma = 0.013
    else:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        shadow_mask = np.clip(1.0 - luma * 1.8, 0.0, 1.0)
        r = (luma + (r - luma) * 0.94) * 0.97 + 0.015
        g = (luma + (g - luma) * 0.94) * 0.972 + 0.018 + shadow_mask * 0.006
        b = (luma + (b - luma) * 0.93) * 0.968 + 0.016 + shadow_mask * 0.004
        out = np.clip((np.stack([r, g, b], axis=-1) - 0.5) * 1.05 + 0.5, 0.0, 1.0)
        grain_sigma = 0.015

    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    vignette = 1.0 - np.clip((dist2 - 0.62) * (0.09 if tone == "COLOR_WARM" else 0.14), 0.0, 0.18)
    out = np.clip(out * vignette[:, :, None] + rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32), 0.0, 1.0)
    return Image.fromarray((out * 255.0).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.28))


class Flux2VisualOracle:
    """Single-backbone unified Visual Oracle: FLUX.2-klein-4B + mounted Qwen3-4B Director LoRA."""

    def __init__(self, pipe, bw_rate: float = 0.12, use_static_cache: bool = False):
        self.pipe = pipe
        self.tok = pipe.tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.bw_rate = bw_rate
        self.use_static_cache = use_static_cache
        self._recent_worlds = collections.deque(maxlen=4)

    @classmethod
    def from_pretrained(
        cls,
        base_model_id: str = "black-forest-labs/FLUX.2-klein-4B",
        director_lora_path: str = "project-tharsis/infinite-book-of-images",
        director_lora_subfolder: Optional[str] = "director_lora",
        darkroom_lora_path: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        compile_director: bool = False,
        bw_rate: float = 0.12,
    ) -> "Flux2VisualOracle":
        from diffusers import Flux2KleinPipeline
        from peft import PeftModel

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

        pipe = Flux2KleinPipeline.from_pretrained(base_model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        if os.path.isdir(director_lora_path):
            pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, director_lora_path)
        else:
            peft_kwargs = {"subfolder": director_lora_subfolder} if director_lora_subfolder else {}
            pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, director_lora_path, **peft_kwargs)
        pipe.text_encoder.eval()

        if darkroom_lora_path:
            pipe.load_lora_weights(darkroom_lora_path)
        if compile_director:
            pipe.text_encoder.forward = torch.compile(pipe.text_encoder.forward, mode="reduce-overhead", fullgraph=False)
        return cls(pipe=pipe, bw_rate=bw_rate, use_static_cache=compile_director)

    def _pick_world_and_bw(self, user_input: str, rng: random.Random):
        is_crisis = bool(CRISIS_HINTS.search(user_input))
        is_mood = is_crisis or bool(MOOD_OR_CRISIS_HINTS.search(user_input))
        force_bw = (not is_mood) and (rng.random() < self.bw_rate)
        pool = WARM_WORLD_KEYS if is_mood else (BW_WORLD_KEYS if force_bw else ALL_WORLD_KEYS)
        candidates = [k for k in pool if k not in self._recent_worlds] or pool
        w_key = rng.choice(candidates)
        self._recent_worlds.append(w_key)
        return w_key, force_bw, is_crisis

    def __call__(
        self,
        user_input: str = "",
        seed: Optional[int] = None,
        height: int = 768,
        width: int = 768,
        num_inference_steps: int = 4,
    ) -> OracleResult:
        seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        rng = random.Random(seed)
        w_key, force_bw, is_crisis = self._pick_world_and_bw(user_input, rng)
        w_tag, w_shot = WORLDS[w_key]
        q = user_input.strip()
        user_msg = f"[WORLD: {w_tag} | SHOT: {w_shot}]\n{q}" if q else f"[WORLD: {w_tag} | SHOT: {w_shot}]\n"

        prompt_str = self.tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        forced_tone = "BW_AIRY" if force_bw else ("COLOR_WARM" if is_crisis else None)
        if forced_tone:
            prompt_str += f"TONE: {forced_tone}\nSCENE:"

        tone, scene = forced_tone or "COLOR_WIT", ""
        for attempt in range(2):
            if self.use_static_cache:
                enc = self.tok([prompt_str], return_tensors="pt", padding="max_length", max_length=96, truncation=True).to(self.pipe.device)
            else:
                enc = self.tok([prompt_str], return_tensors="pt", truncation=True, max_length=128).to(self.pipe.device)
            in_len = enc["input_ids"].shape[1]
            gen_kwargs = dict(
                max_new_tokens=72,
                temperature=0.78 if attempt == 0 else 0.65,
                top_p=0.92,
                do_sample=True,
                pad_token_id=self.tok.pad_token_id,
            )
            if self.use_static_cache:
                gen_kwargs["cache_implementation"] = "static"
            with torch.no_grad():
                out_ids = self.pipe.text_encoder.generate(**enc, **gen_kwargs)
            raw = self.tok.decode(out_ids[0][in_len:], skip_special_tokens=True)
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if not forced_tone:
                m_t = re.search(r"TONE:\s*(COLOR_WIT|COLOR_WARM|BW_AIRY)", cleaned, flags=re.IGNORECASE)
                tone = m_t.group(1).upper() if m_t else "COLOR_WIT"
            m_s = re.search(r"SCENE:\s*(.+)", cleaned, flags=re.IGNORECASE | re.DOTALL)
            scene_raw = (m_s.group(1) if m_s else cleaned).strip()
            scene_lines = scene_raw.splitlines()
            scene = (scene_lines[0] if scene_lines else "").strip().strip('"').strip("'")
            bad = any(re.search(pat, scene, flags=re.IGNORECASE) for pat in BANNED_RUNTIME)
            if scene and not bad:
                break

        if not scene:
            scene = FALLBACK_SCENE

        prefix = STYLE_PREFIXES.get(tone, STYLE_PREFIXES["COLOR_WIT"])
        gen = torch.Generator(device=self.pipe.device).manual_seed(seed)
        with self.pipe.text_encoder.disable_adapter():
            raw_img = self.pipe(
                prompt=f"{prefix} {scene}",
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=1.0,
                generator=gen,
            ).images[0]

        final_img = apply_darkroom_v3(raw_img, tone=tone, seed=seed)
        return OracleResult(image=final_img, tone=tone, scene=scene, world_key=w_key, safety_helpline=is_crisis)
