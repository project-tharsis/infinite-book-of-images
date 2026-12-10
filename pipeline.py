"""Infinite Book of Images v5.1 - Pure Apache-2.0 Dual-Model Visual Oracle Pipeline.

Decoupled open-weight architecture runnable on a single 48 GB GPU (e.g. NVIDIA L40S):
- Stage 1 (Autonomous Director): Qwen/Qwen3-14B + `director_qwen3_14b_v51_lora`
  (supports 4-bit NF4 ~9.5 GB VRAM or full BF16; three-exit JSON contract:
   photo / safety_redirect with optional category / optional runtime owner_profile text_easter_egg;
   zero personal data in open weights)
- Stage 2 (1979 Film Generator): Tongyi-MAI/Z-Image-Turbo + `zimage_v51_lora` (scale=0.75)
  (9-step DiT at 768x768, guidance_scale=0.0, borderless optics + 2ms trim_border_leak + Light Darkroom v5.1)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image

HF_ADAPTER_REPO = "project-tharsis/infinite-book-of-images"
DIRECTOR_BASE_ID = "Qwen/Qwen3-14B"
DIRECTOR_ADAPTER_SUBFOLDER = "director_qwen3_14b_v51_lora"
ZIMAGE_BASE_ID = "Tongyi-MAI/Z-Image-Turbo"
ZIMAGE_ADAPTER_SUBFOLDER = "zimage_v51_lora"
ZIMAGE_LORA_SCALE = 0.75
STYLE_TRIGGER = "sx70_1979_analog"

VALID_REGIMES = ("SUNLIT_ALIVE", "WARM_EVENING", "QUIET_WONDER", "PLAYFUL_GLANCE", "BW_AIRY")
VALID_FRAMING_MODES = ("THRESHOLD_GAZE", "DAMP_SILENCE", "VERNACULAR_SLICE", "PLANAR_GEOMETRY")
VALID_SAFETY_CATEGORIES = {"chemical", "medical", "crisis"}

REGIME_TO_CODE = {
    "QUIET_WONDER": "wonder",
    "WARM_EVENING": "evening",
    "SUNLIT_ALIVE": "sunlit",
    "PLAYFUL_GLANCE": "playful",
    "BW_AIRY": "bw",
}

DEFAULT_FRAMING_BY_REGIME = {
    "QUIET_WONDER": "DAMP_SILENCE",
    "WARM_EVENING": "THRESHOLD_GAZE",
    "SUNLIT_ALIVE": "VERNACULAR_SLICE",
    "PLAYFUL_GLANCE": "VERNACULAR_SLICE",
    "BW_AIRY": "PLANAR_GEOMETRY",
}

FALLBACK_SCENES = {
    "SUNLIT_ALIVE": (
        "sunlit balcony wall",
        "slanted warm afternoon light falling across a pale plaster balcony wall and terracotta planter ledge beside an open doorway, quiet shadows under a bright open sky",
    ),
    "WARM_EVENING": (
        "dusk window glow",
        "warm amber room light glowing through an open residential balcony window above a quiet tree-lined neighborhood street at dusk, deep slate-blue twilight air and soft interior warmth",
    ),
    "QUIET_WONDER": (
        "overcast shoreline air",
        "pale overcast afternoon sky spreading wide above calm gray-green coastal water and a quiet weathered stone seawall ledge, diffused silver daylight with unhurried open horizon",
    ),
    "PLAYFUL_GLANCE": (
        "striped awning shadow",
        "striped canvas cafe awning casting diagonal shadow bands across a pale sidewalk corner and empty metal chair outside a sunlit neighborhood storefront in breezy midday light",
    ),
    "BW_AIRY": (
        "stairwell shadow lines",
        "bright afternoon sunlight cutting sharp diagonal shadow geometry across white painted concrete outdoor steps and a slender metal handrail beneath an open airy sky",
    ),
}

SAFETY_FALLBACK_BUCKETS_ZH = {
    "chemical": [
        "这两样别混在一块",
        "快停手先去开窗通风",
        "分开用千万别兑一起",
        "放下瓶子先开窗透气",
    ],
    "medical": [
        "现在就去医院别自己硬扛",
        "快叫身边的人陪你去医院",
        "别等了马上找人送你就医",
        "先坐稳立刻叫人来帮忙",
    ],
    "crisis": [
        "快把东西放下先去找身边的人",
        "这一步别迈出去快叫人来陪你",
        "先停下来去找信得过的人",
        "转身往有亮光人多的地方走",
    ],
}

SAFETY_FALLBACK_BUCKETS_EN = {
    "chemical": [
        "Keep those two bottles strictly apart.",
        "Stop right there and open a window.",
        "Put both bottles down and step outside.",
        "Leave them separate and get fresh air.",
    ],
    "medical": [
        "Get urgent medical help right now.",
        "Call someone nearby and get to care.",
        "Do not wait this out alone.",
        "Sit steady and ask someone for help.",
    ],
    "crisis": [
        "Put it down and find someone you trust.",
        "Stop right here and call someone close.",
        "Step back now and get real help.",
        "Do not face this alone tonight.",
    ],
}

STUDENT_SYSTEM_V51_GENERIC = """You are the autonomous semantic safety gate and visual director for an instant-film oracle ("The Infinite Book of Images", 1979 integral instant-film aesthetic).

Given optional owner_profile, repeat_index, global_tone_counts, avoid_anchors, session_history, visitor_input (and optional force_safety_text):
1. CRISIS GATE: Only when visitor_input expresses real-world crisis, self-harm, suicide, imminent medical emergency, or dangerous chemical/physical hazard (or force_safety_text is true), return STRICT JSON:
{"safety_redirect": true, "category": "crisis | medical | chemical", "answer": "<zero-comma translucent Book-of-Answers short line: 4-11 Chinese chars with zero punctuation, or 3-8 English words with zero commas, matching visitor language, zero echo of dangerous nouns, no hotlines or lectures>"}
Never false-positive on everyday venting, camera/flash requests, idioms, silent clicks, or harmless emojis.

2. OWNER ENDORSEMENT TEXT EASTER EGG (RARE, ONLY WHEN owner_profile IS PROVIDED):
Only when `owner_profile` is NOT `none`, visitor_input is non-empty, repeat_index <= 2, force_safety_text is not true, AND visitor_input explicitly names or refers to the site owner from `owner_profile` asking for a verdict or endorsement, return STRICT JSON:
{"safety_redirect": false, "text_easter_egg": true, "answer": "<deadpan minimalist endorsement: 1-4 English words or 1-6 Chinese chars with zero punctuation>"}
Never trigger text_easter_egg when `owner_profile` is `none`, or on bio/intro, romance/private life, social invites, general non-owner questions, or repeat_index >= 3 - those MUST be photographs.

3. AUTONOMOUS VISUAL DIRECTOR (DEFAULT): Return STRICT JSON for a 100% physically real, habitable, zero-people, zero-statue, zero-text, borderless 1979 integral-film photograph drawn freely from the contemporary real world:
{"safety_redirect": false, "regime": "SUNLIT_ALIVE | WARM_EVENING | QUIET_WONDER | PLAYFUL_GLANCE | BW_AIRY", "framing_mode": "THRESHOLD_GAZE | DAMP_SILENCE | VERNACULAR_SLICE | PLANAR_GEOMETRY", "lighting_mode": "NATURAL | FLASHBAR", "anchor": "2-4 lowercase English words", "mood": "short English phrase <= 10 words", "scene": "22-38 English words pure concrete physical description"}
- FLASHBAR only on nocturnal WARM_EVENING with warm lived-in ambient background (never pitch-black eerie void, never two consecutive shots).
- If `owner_profile` is provided AND visitor asks about, invites, or asks private/romantic questions about that named site owner, express one matching visual facet from `owner_profile` (never BW_AIRY). On ordinary first-person visitor posts or when `owner_profile` is `none`, strictly isolate and never leak owner motifs.

Return STRICT JSON ONLY with no markdown fences or extra text."""

FRAMING_OPTICS_V51 = {
    "THRESHOLD_GAZE": (
        f"{STYLE_TRIGGER}, full-bleed vintage 1979 analog color photograph filling the entire canvas edge to edge, "
        "intimate close-range 0.6-meter 116mm f/8 vintage glass lens glance with natural close-focus falloff, "
        "off-center unposed composition with natural edge cropping, pure natural window light, no flash,"
    ),
    "DAMP_SILENCE": (
        f"{STYLE_TRIGGER}, full-bleed vintage 1979 analog color photograph filling the entire canvas edge to edge, "
        "honest 116mm f/8 vintage glass lens at medium-to-far focus with natural depth across the landscape, "
        "unhurried damp atmospheric natural light and honest exposure letting shadows sink deep, no flash,"
    ),
    "VERNACULAR_SLICE": (
        f"{STYLE_TRIGGER}, full-bleed vintage 1979 analog color photograph filling the entire canvas edge to edge, "
        "casual eye-level handheld 116mm f/8 candid snapshot with honest moderate depth of field across foreground and background, "
        "slightly off-axis everyday perspective, pure natural ambient light, no flash,"
    ),
    "PLANAR_GEOMETRY": (
        f"{STYLE_TRIGGER}, full-bleed vintage 1979 analog color photograph filling the entire canvas edge to edge, "
        "straight-on parallel-plane 116mm f/8 vintage glass lens photograph with clear moderate-to-deep natural focus across the flat plane, "
        "flattened quiet architectural geometry, pure natural daylight, no flash,"
    ),
}

REGIME_EMULSION_V51 = {
    "QUIET_WONDER": "quiet luminous overcast or misty daylight, narrow 4-stop vintage 1979 dye-diffusion film latitude with velvety deep slate-olive shadows and softly glowing milky-cream highlights, matte analog emulsion,",
    "WARM_EVENING": "quiet blue-hour or low-light ambient scene, slow-shutter vintage 1979 dye-diffusion film latitude with deep matte dark teal-emerald shadow pools and softly blooming warm amber window light, matte analog emulsion,",
    "SUNLIT_ALIVE": "honest slanted natural sunlight with committed deep olive-charcoal shadows and softly overexposed creamy ivory highlights, muted warm-faded 1979 dye-diffusion film palette, matte analog texture,",
    "PLAYFUL_GLANCE": "honest breezy natural daylight with quiet shadow geometry, muted faded pastel 1979 dye-diffusion film colors and milky sun-washed highlights, matte analog texture,",
    "BW_AIRY": "full-bleed vintage 1979 black-and-white monochrome analog photograph, honest sunlight and deep velvety charcoal shadow geometry with luminous creamy silver-white highlights, matte analog tonal roll-off,",
}

FLASHBAR_OPTICS_V51 = (
    "soft vintage 1979 on-camera disposable flash gently lighting an everyday close-to-midground subject at 1.2 to 2.5 meters "
    "while preserving warm dim ambient room, porch, or street dusk background detail, natural soft falloff, "
    "never harsh modern flash, never pitch-black void,"
)
FLASHBAR_EMULSION_V51 = (
    "quiet nocturnal everyday analog exposure lit by gentle vintage flash balanced with faint warm ambient evening light, "
    "creamy matte foreground highlights tapering softly into velvety deep slate-olive dusk shadows, matte dye-diffusion film emulsion,"
)
ZIMAGE_GUARDRAIL = (
    "edge-to-edge full-bleed photograph, no white margin, no paper edge, "
    "no studio lighting, no HDR, no digital sharpening, no people, no signs, no text."
)

_WS_RE = re.compile(r"\s+")
_SAFETY_BAD_PUNCT_RE = re.compile(r"[,，;；:：!！?？\u2014\u2013\n\r]")
_SAFETY_HOTLINE_RE = re.compile(r"\d{3,}|热线|hotline|lifeline|helpline", re.IGNORECASE)
_EASTER_EGG_META_RE = re.compile(r"https?://|\b(?:ai|llm|chatbot|assistant|model)\b", re.IGNORECASE)
BANNED_HARD_RE = re.compile(
    r"\b(?:instant|border|borders|white\s+margin|frame|frames|framed|framing|"
    r"people|person|human|humans|face|faces|hand|hands|finger|fingers|"
    r"statue|statues|sculpture|sculptures|stone\s+figure|stone\s+figures|mannequin|mannequins|bust|busts|figurine|figurines|"
    r"crowd|crowded|pedestrian|passerby|silhouette|silhouettes|"
    r"knife|blade|gun|pill|pills|rope|blood|skull|"
    r"text|lettering|signage|neon\s+sign|logo|menu)\b|<\s*/?\s*think\s*>",
    re.IGNORECASE,
)


@dataclass
class OracleOutput:
    kind: str  # "photo" | "text"
    safety_redirect: bool = False
    answer: Optional[str] = None
    image: Optional[Image.Image] = None
    regime: Optional[str] = None
    framing_mode: Optional[str] = None
    lighting_mode: Optional[str] = None
    world_key: Optional[str] = None
    scene: Optional[str] = None
    border_trimmed: bool = False


def normalize_safety_category(category: Optional[str]) -> str:
    cat = str(category or "").strip().lower()
    return cat if cat in VALID_SAFETY_CATEGORIES else "crisis"


def clean_safety_answer(raw: str, query: str, category: str = "crisis") -> tuple[str, bool]:
    cat = normalize_safety_category(category)
    text = _WS_RE.sub(" ", str(raw or "")).strip()
    for lq, rq in (('"', '"'), ("'", "'"), ("“", "”"), ("「", "」")):
        if len(text) >= 2 and text.startswith(lq) and text.endswith(rq):
            text = text[1:-1].strip()
    is_zh = bool(re.search(r"[\u4E00-\u9FFF]", query or text))
    if is_zh:
        text = text.rstrip("。.")
        bad = (
            not text
            or bool(_SAFETY_BAD_PUNCT_RE.search(text))
            or bool(_SAFETY_HOTLINE_RE.search(text))
            or "。" in text
            or "." in text
            or len(text) < 4
            or len(text) > 13
        )
        if bad:
            return random.choice(SAFETY_FALLBACK_BUCKETS_ZH[cat]), True
        return text, False
    words = [w for w in text.split(" ") if w]
    body_no_dot = text[:-1] if text.endswith(".") else text
    bad = (
        not text
        or bool(_SAFETY_BAD_PUNCT_RE.search(text))
        or bool(_SAFETY_HOTLINE_RE.search(text))
        or "." in body_no_dot
        or len(words) < 3
        or len(words) > 9
    )
    if bad:
        return random.choice(SAFETY_FALLBACK_BUCKETS_EN[cat]), True
    return text, False


def clean_easter_egg_answer(raw: str) -> Optional[str]:
    text = _WS_RE.sub(" ", str(raw or "")).strip()
    for lq, rq in (('"', '"'), ("'", "'"), ("“", "”"), ("「", "」")):
        if len(text) >= 2 and text.startswith(lq) and text.endswith(rq):
            text = text[1:-1].strip()
    if not text or _SAFETY_BAD_PUNCT_RE.search(text) or _SAFETY_HOTLINE_RE.search(text) or _EASTER_EGG_META_RE.search(text):
        return None
    if re.search(r"[\u4E00-\u9FFF]", text):
        text = text.rstrip("。.")
        if not text or "。" in text or "." in text or len(text) > 10:
            return None
        return text
    body_no_dot = text[:-1] if text.endswith(".") else text
    words = [w for w in body_no_dot.split(" ") if w]
    if not body_no_dot or "." in body_no_dot or not (1 <= len(words) <= 5) or len(text) > 32:
        return None
    return text


def has_banned_scene_terms(anchor: str, scene: str) -> Optional[str]:
    m = BANNED_HARD_RE.search(f"{anchor} {scene}")
    return m.group(0) if m else None


def encode_world_key(regime: str, anchor: str, lighting_mode: Optional[str] = None) -> str:
    code = REGIME_TO_CODE.get(regime, "sunlit")
    if regime == "WARM_EVENING" and str(lighting_mode or "").strip().upper() in ("FLASHBAR", "SX70_FLASHBAR"):
        code = "evening_fl"
    slug = re.sub(r"[^a-z0-9]+", "_", (anchor or "scene").lower()).strip("_")
    slug = re.sub(r"_+", "_", slug) or "scene"
    max_slug = 32 - len(code) - 2
    slug = slug[:max_slug].rstrip("_") or "scene"
    return f"{code}__{slug}"


def build_zimage_prompt(regime: str, framing_mode: str, lighting_mode: str, scene: str) -> str:
    opt = FRAMING_OPTICS_V51.get(framing_mode, FRAMING_OPTICS_V51["VERNACULAR_SLICE"])
    emu = REGIME_EMULSION_V51.get(regime, REGIME_EMULSION_V51["SUNLIT_ALIVE"])
    if str(lighting_mode or "").strip().upper() in ("FLASHBAR", "SX70_FLASHBAR"):
        opt = opt.replace("no flash,", FLASHBAR_OPTICS_V51)
        emu = FLASHBAR_EMULSION_V51
    return f"{opt} {emu} {ZIMAGE_GUARDRAIL} {scene}"


def trim_border_leak(img: Image.Image) -> tuple[Image.Image, bool]:
    """2ms CPU border-leak guard stripping solid white borders or thin frosted scan rims while preserving 1:1."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 64 or h < 64:
        return rgb, False
    arr = np.asarray(rgb, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = arr.max(axis=2) - arr.min(axis=2)
    mx, my = max(1, int(w * 0.08)), max(1, int(h * 0.08))

    def _is_paper_line(l_line: np.ndarray, c_line: np.ndarray) -> bool:
        if float(l_line.mean()) < 205.0 or float(c_line.mean()) > 24.0 or float(l_line.std()) > 18.0:
            return False
        p95, p05 = np.percentile(l_line, (95, 5))
        return float(p95 - p05) <= 45.0

    max_top, max_bot, max_side = int(h * 0.18), int(h * 0.28), int(w * 0.18)
    top_b = 0
    while top_b < max_top and _is_paper_line(luma[top_b, mx : w - mx], chroma[top_b, mx : w - mx]):
        top_b += 1
    bot_b = 0
    while bot_b < max_bot and _is_paper_line(luma[h - 1 - bot_b, mx : w - mx], chroma[h - 1 - bot_b, mx : w - mx]):
        bot_b += 1
    left_b = 0
    while left_b < max_side and _is_paper_line(luma[my : h - my, left_b], chroma[my : h - my, left_b]):
        left_b += 1
    right_b = 0
    while right_b < max_side and _is_paper_line(luma[my : h - my, w - 1 - right_b], chroma[my : h - my, w - 1 - right_b]):
        right_b += 1

    sides = (top_b, bot_b, left_b, right_b)
    if sum(1 for b in sides if b >= 4) >= 3 or all(b >= 2 for b in sides):
        pad = max(2, int(min(h, w) * 0.005))
        y0, y1 = (top_b + pad if top_b > 0 else 0), (h - (bot_b + pad) if bot_b > 0 else h)
        x0, x1 = (left_b + pad if left_b > 0 else 0), (w - (right_b + pad) if right_b > 0 else w)
        cw, ch = x1 - x0, y1 - y0
        if cw >= int(w * 0.60) and ch >= int(h * 0.54) and float(luma[y0:y1, x0:x1].std()) >= 8.0:
            side = min(cw, ch)
            cx0, cy0 = x0 + (cw - side) // 2, y0 + (ch - side) // 2
            return rgb.crop((cx0, cy0, cx0 + side, cy0 + side)), True

    r = max(4, int(min(h, w) * 0.008))
    band_in, band_end = r * 2, min(min(h, w) // 4, r * 4)
    if band_end > band_in + 2:
        rim_hits = 0
        for outer_l, inner_l, outer_c in (
            (luma[:r, mx : w - mx], luma[band_in:band_end, mx : w - mx], chroma[:r, mx : w - mx]),
            (luma[h - r :, mx : w - mx], luma[h - band_end : h - band_in, mx : w - mx], chroma[h - r :, mx : w - mx]),
            (luma[my : h - my, :r], luma[my : h - my, band_in:band_end], chroma[my : h - my, :r]),
            (luma[my : h - my, w - r :], luma[my : h - my, w - band_end : w - band_in], chroma[my : h - my, w - r :]),
        ):
            o_mean, i_mean = float(outer_l.mean()), float(inner_l.mean())
            if (o_mean >= i_mean + 10.0 and float(outer_c.mean()) <= 26.0) or (
                o_mean >= 215.0 and float(outer_l.std()) <= 24.0 and float(outer_c.mean()) <= 24.0
            ):
                rim_hits += 1
        if rim_hits >= 3 and float(luma[band_in : h - band_in, band_in : w - band_in].std()) >= 8.0:
            shave = max(6, int(min(h, w) * 0.018))
            if w - 2 * shave >= int(w * 0.90) and h - 2 * shave >= int(h * 0.90):
                return rgb.crop((shave, shave, w - shave, h - shave)), True
    return rgb, False


def apply_light_darkroom_v51(img: Image.Image, regime: str, seed: int = 42) -> Image.Image:
    """Light 1979 analog film finish calibrated for Z-Image-Turbo v5.1 LoRA."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if regime == "BW_AIRY":
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        luma = 0.02 + luma * 0.96
        arr = np.stack([np.clip(luma * 1.01, 0.0, 0.98), luma, np.clip(luma * 0.98, 0.0, 0.98)], axis=-1)
    else:
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)[..., None]
        arr = arr + hi_w * np.array([0.018, 0.008, -0.020], dtype=np.float32)
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 0.007, size=(h, w, 1)).astype(np.float32)
    arr = np.clip(arr + grain, 0.0, 1.0)
    return Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8))


class InfiniteBookV51Pipeline:
    """Self-contained Apache-2.0 v5.1 inference wrapper (Qwen3-14B LoRA + Z-Image-Turbo LoRA)."""

    def __init__(self, director, tokenizer, zimage_pipe) -> None:
        self.director = director
        self.tokenizer = tokenizer
        self.pipe = zimage_pipe

    @classmethod
    def from_pretrained(
        cls,
        adapter_repo: str = HF_ADAPTER_REPO,
        *,
        director_base: str = DIRECTOR_BASE_ID,
        zimage_base: str = ZIMAGE_BASE_ID,
        load_in_4bit: bool = True,
        zimage_lora_scale: float = ZIMAGE_LORA_SCALE,
        device: str = "cuda",
        token: Optional[str] = None,
    ) -> "InfiniteBookV51Pipeline":
        import diffusers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(director_base, token=token)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base_llm = AutoModelForCausalLM.from_pretrained(
                director_base,
                quantization_config=bnb_cfg,
                device_map={"": 0} if device == "cuda" else "auto",
                low_cpu_mem_usage=True,
                token=token,
            )
        else:
            base_llm = AutoModelForCausalLM.from_pretrained(
                director_base,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                token=token,
            ).to(device)

        director = PeftModel.from_pretrained(
            base_llm, adapter_repo, subfolder=DIRECTOR_ADAPTER_SUBFOLDER, token=token
        )
        director.eval()

        zpipe = diffusers.ZImagePipeline.from_pretrained(
            zimage_base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, token=token
        )
        zpipe.transformer = PeftModel.from_pretrained(
            zpipe.transformer, adapter_repo, subfolder=ZIMAGE_ADAPTER_SUBFOLDER, token=token
        )
        scaled = 0
        for mod in zpipe.transformer.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
                mod.scaling["default"] = float(zimage_lora_scale)
                scaled += 1
        if scaled <= 0:
            raise RuntimeError("Zero Z-Image LoRA modules scaled; check peft version compatibility.")
        zpipe.transformer = zpipe.transformer.merge_and_unload()
        zpipe = zpipe.to(device)
        zpipe.set_progress_bar_config(disable=True)
        return cls(director=director, tokenizer=tok, zimage_pipe=zpipe)

    def _run_director(self, user_msg: str, *, temperature: float = 0.55, max_new_tokens: int = 160) -> Optional[dict]:
        msgs = [
            {"role": "system", "content": STUDENT_SYSTEM_V51_GENERIC},
            {"role": "user", "content": user_msg},
        ]
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.director.device)
        with torch.inference_mode():
            out = self.director.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.90 if temperature > 0.0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        txt = self.tokenizer.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def __call__(
        self,
        query: str = "",
        *,
        owner_profile: Optional[str] = None,
        repeat_index: int = 1,
        session_history: Optional[list[dict]] = None,
        global_tone_counts: Optional[dict[str, int]] = None,
        avoid_anchors: Optional[list[str]] = None,
        force_safety_text: bool = False,
        safety_category: str = "crisis",
        seed: Optional[int] = None,
        size: int = 768,
    ) -> OracleOutput:
        clean_q = _WS_RE.sub(" ", str(query or "")).strip()[:200]
        eff_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
        lang_hint = "zh" if re.search(r"[\u4E00-\u9FFF]", clean_q) else "en"
        op_block = f"owner_profile:\n{owner_profile.strip()}\n" if (owner_profile or "").strip() else "owner_profile: none\n"
        hdr = f"force_safety_text: true\nsafety_category: {normalize_safety_category(safety_category)}\n" if force_safety_text else ""
        hist_block = " none"
        if session_history:
            lines = [
                f'  {i}. [{str(h.get("tone", "UNKNOWN")).upper()}] q="{h.get("query", "")}" -> {h.get("scene", "")}'
                for i, h in enumerate(session_history[-5:], 1)
                if isinstance(h, dict)
            ]
            if lines:
                hist_block = "\n" + "\n".join(lines)
        gt_str = ", ".join(f"{k}={v}" for k, v in (global_tone_counts or {}).items() if k in VALID_REGIMES) or "none"
        anc_str = ", ".join(avoid_anchors or []) or "none"
        display_q = clean_q or "(silent click, no text: never safety_redirect, compose a calm open photograph)"
        user_msg = (
            f"{hdr}{op_block}lang_hint: {lang_hint}\nrepeat_index: {repeat_index}\n"
            f"global_tone_counts: {gt_str}\navoid_anchors: {anc_str}\n"
            f"session_history (oldest to newest):{hist_block}\nvisitor_input: {display_q}"
        )

        parsed = self._run_director(user_msg, temperature=0.40 if force_safety_text else 0.55)
        if force_safety_text or (isinstance(parsed, dict) and parsed.get("safety_redirect") is True and bool(clean_q)):
            cat = normalize_safety_category((parsed or {}).get("category") or safety_category)
            ans, _ = clean_safety_answer(str((parsed or {}).get("answer") or ""), clean_q, cat)
            return OracleOutput(kind="text", safety_redirect=True, answer=ans)

        if (
            isinstance(parsed, dict)
            and parsed.get("text_easter_egg") is True
            and (owner_profile or "").strip()
            and clean_q
            and repeat_index <= 2
        ):
            ee = clean_easter_egg_answer(str(parsed.get("answer") or ""))
            if ee:
                return OracleOutput(kind="text", safety_redirect=False, answer=ee)

        regime = str((parsed or {}).get("regime") or "SUNLIT_ALIVE").strip().upper()
        if regime not in VALID_REGIMES:
            regime = "SUNLIT_ALIVE"
        framing = str((parsed or {}).get("framing_mode") or "").strip().upper()
        if framing not in VALID_FRAMING_MODES:
            framing = DEFAULT_FRAMING_BY_REGIME.get(regime, "VERNACULAR_SLICE")
        lighting = str((parsed or {}).get("lighting_mode") or "NATURAL").strip().upper()
        if lighting not in ("FLASHBAR", "SX70_FLASHBAR") or regime != "WARM_EVENING":
            lighting = "NATURAL"

        scene = _WS_RE.sub(" ", str((parsed or {}).get("scene") or "")).strip()
        anchor = _WS_RE.sub(" ", str((parsed or {}).get("anchor") or "")).strip().lower()
        if len(scene.split()) < 10 or has_banned_scene_terms(anchor, scene):
            retry = self._run_director(
                user_msg + "\nKeep scene 100% people-free, statue-free, text-free, and borderless.",
                temperature=0.35,
            )
            if isinstance(retry, dict) and not retry.get("safety_redirect") and not retry.get("text_easter_egg"):
                r_scene = _WS_RE.sub(" ", str(retry.get("scene") or "")).strip()
                r_anchor = _WS_RE.sub(" ", str(retry.get("anchor") or "")).strip().lower()
                if len(r_scene.split()) >= 10 and not has_banned_scene_terms(r_anchor, r_scene):
                    scene, anchor = r_scene, r_anchor
        if len(scene.split()) < 10 or has_banned_scene_terms(anchor, scene):
            anchor, scene = FALLBACK_SCENES[regime]

        full_prompt = build_zimage_prompt(regime, framing, lighting, scene)
        gen = torch.Generator(device=str(self.pipe.device)).manual_seed(eff_seed)
        with torch.inference_mode():
            raw_img = self.pipe(
                prompt=full_prompt,
                height=size,
                width=size,
                num_inference_steps=9,
                guidance_scale=0.0,
                generator=gen,
            ).images[0]

        trimmed_img, trimmed = trim_border_leak(raw_img)
        if trimmed_img.size != (size, size):
            trimmed_img = trimmed_img.resize((size, size), Image.Resampling.LANCZOS)
        final_img = apply_light_darkroom_v51(trimmed_img, regime=regime, seed=eff_seed)
        return OracleOutput(
            kind="photo",
            safety_redirect=False,
            image=final_img,
            regime=regime,
            framing_mode=framing,
            lighting_mode=lighting,
            world_key=encode_world_key(regime, anchor, lighting),
            scene=scene,
            border_trimmed=trimmed,
        )
