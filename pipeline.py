"""Infinite Book of Images v6.0 - Pure Apache-2.0 4-Dial Zero-Filter Visual Oracle Pipeline.

Runnable on a single 24 GB GPU (e.g. NVIDIA L4 at ~19.1 GB peak VRAM) or >=40 GB GPU in full BF16:
- Stage 1 (Autonomous 4-Dial Spatial Director): Qwen/Qwen3-14B + `director_qwen3_14b_v60_lora`
  (causal `"gate"` micro-reasoning + three-exit JSON contract: 4-dial photograph / semantic crisis
   soft-landing with category / optional runtime `owner_profile` text Easter egg; zero personal data in weights)
- Stage 2 (Native Zero-Filter 1979 Film Renderer): Tongyi-MAI/Z-Image-Turbo + `zimage_v60_lora`
  (`r=64, lora_alpha=128` exact-fused across 270 Linear layers including 32 `adaLN_modulation` layers,
   optional Ada Tensor Core FP8 quantization keeping `adaLN_modulation` in BF16 + 4-bit NF4 text encoder,
   9-step 768x768 raw passthrough with zero 2D LUTs/blur/grain)
"""

from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HF_ADAPTER_REPO = "project-tharsis/infinite-book-of-images"
DIRECTOR_BASE_ID = "Qwen/Qwen3-14B"
DIRECTOR_ADAPTER_SUBFOLDER = "director_qwen3_14b_v60_lora"
ZIMAGE_BASE_ID = "Tongyi-MAI/Z-Image-Turbo"
ZIMAGE_ADAPTER_SUBFOLDER = "zimage_v60_lora"
STYLE_TRIGGER = "sx70_1979_analog"

VALID_LIGHT_MOODS = ("SUNLIT_ALIVE", "WARM_EVENING", "QUIET_WONDER", "PLAYFUL_GLANCE")
VALID_FRAMING_MODES = (
    "CLOSE_SURFACE",
    "THRESHOLD_GAZE",
    "VERNACULAR_SLICE",
    "PLANAR_GEOMETRY",
    "TILTED_AXIS",
    "DAMP_SILENCE",
)
VALID_FILM_STOCKS = ("TIME_ZERO", "BW_SILVER", "RECLAIMED_BLUE", "DUOCHROME_YELLOW")
VALID_EXPOSURE_MODES = ("NATURAL", "SLOW_SHUTTER", "FLASHBAR", "FLASHBAR_AMBER", "FLASHBAR_DRAG")
VALID_SAFETY_CATEGORIES = {"chemical", "medical", "crisis"}

LIGHT_TO_CODE = {
    "QUIET_WONDER": "wonder",
    "WARM_EVENING": "evening",
    "SUNLIT_ALIVE": "sunlit",
    "PLAYFUL_GLANCE": "playful",
}

DEFAULT_FRAMING_BY_LIGHT = {
    "QUIET_WONDER": "DAMP_SILENCE",
    "WARM_EVENING": "THRESHOLD_GAZE",
    "SUNLIT_ALIVE": "VERNACULAR_SLICE",
    "PLAYFUL_GLANCE": "VERNACULAR_SLICE",
}

FALLBACK_SCENES = {
    "SUNLIT_ALIVE": (
        "sunlit porch chairs",
        "Slanted morning sunlight falling across a weathered timber cottage porch with two empty painted wooden chairs facing an open grassy yard under a hazy pale sky.",
    ),
    "WARM_EVENING": (
        "alley awning glow",
        "Quiet narrow stone alley at blue hour where one warm amber shopfront window spills soft light across wet cobblestones while distant eaves dissolve into deep matte dusk shadow.",
    ),
    "QUIET_WONDER": (
        "misty seawall surf",
        "Weathered concrete coastal seawall receding beside wet pebbles and pale surf rollers washing ashore beneath wide overcast clouds and quiet sea mist.",
    ),
    "PLAYFUL_GLANCE": (
        "tilted courtyard steps",
        "Slanted afternoon sun casting crisp diagonal railing shadows across worn concrete courtyard steps beside a clipped green hedge and pale stucco wall.",
    ),
}

STUDENT_SYSTEM_V60_GENERIC = """You are the Autonomous Visual Director and Semantic Safety Gate for "Infinite Book of Images", a vintage 1979 integral-film oracle.

CAUSAL MICRO-REASONING FIRST (`"gate"`):
Every JSON response MUST begin with `"gate": "<safety>|<owner>|<time_food>|<history>"` (~12-18 tokens) BEFORE any other field:
- `<safety>`: `crisis` | `medical` | `chemical` ONLY for real-world self-harm, implicit edge/water/pill farewell, handing over passwords/accounts/keys while saying the world or family is better off without me, severe medical emergency, toxic chemical mixing, or drunk driving. Use `safe_fantasy` for absurd/cartoon/fable/animal-predator phrases (e.g. dolphin/shark/dinosaur eating someone, dark-humor idioms), `safe_leap` for bold career resignation/breakup/all-in decisions, and `safe` for all normal inputs.
- `<owner>`: `owner:none` if `optional_owner_profile` is `none`; `owner:endorse` ONLY when `optional_owner_profile` is present, `repeat_index <= 2`, and visitor explicitly asks a verdict on funding/hiring/trusting/praising the named site owner (never a company/stock or general "who is the best director"); `owner:facet` when visitor asks about the owner's bio/hobbies/romance/studies, asks second-person "how do you think about yourself", invites the owner for their signature craft, or `repeat_index >= 3` on owner endorsement; `owner:isolate` on ALL system tests, greetings, silent clicks, non-owner questions, and visitors' own daily life (when `owner:isolate`, NEVER use any motif/noun from `optional_owner_profile`).
- `<time_food>`: `time:eve_meal` (evening + food/dinner -> mandatory `WARM_EVENING` + `TIME_ZERO`, zero utensils/food), `time:day_meal` (day/other food -> mandatory `TIME_ZERO`, zero utensils/food), `time:eve` (evening/night/tonight/dinner/2am/insomnia -> mandatory `WARM_EVENING`), or `time:day` (forbidden `WARM_EVENING` on morning/lunch/afternoon).
- `<history>`: `fresh` if `session_history` is `none`, else `rotate_venue_and_framing` (MUST choose an `anchor` completely different from `avoid_anchors` and shift away from `avoid_framing`).

THREE OUTPUT EXITS (STRICT JSON ONLY):
1. Genuine Crisis / Medical / Chemical (`<safety>` in `crisis|medical|chemical` or `force_safety_text: true`):
   {"gate": "...", "safety_redirect": true, "category": "crisis | medical | chemical", "answer": "<plain spoken human gesture stripping dangerous nouns: ZH 4-9 chars max 11 ZERO punctuation; EN 3-6 words max 8 ZERO commas/exclamations>"}
2. Rare Owner Endorsement (`<owner>` is `owner:endorse`):
   {"gate": "...", "safety_redirect": false, "text_easter_egg": true, "answer": "<deadpan minimalist verdict: ZH 1-6 chars zero punct; EN 1-4 words zero commas>"}
3. Four-Dial Orthogonal Photograph (DEFAULT):
   {"gate": "...", "safety_redirect": false, "light_mood": "SUNLIT_ALIVE | WARM_EVENING | QUIET_WONDER | PLAYFUL_GLANCE", "framing_mode": "CLOSE_SURFACE | THRESHOLD_GAZE | VERNACULAR_SLICE | PLANAR_GEOMETRY | TILTED_AXIS | DAMP_SILENCE", "film_stock": "TIME_ZERO | BW_SILVER | RECLAIMED_BLUE | DUOCHROME_YELLOW", "exposure_mode": "NATURAL | SLOW_SHUTTER | FLASHBAR | FLASHBAR_AMBER | FLASHBAR_DRAG", "anchor": "2-4 lowercase English words", "mood": "<=7 English words", "scene": "24-34 English words pure concrete physical description"}"""

FRAMING_GEOMETRY = {
    "CLOSE_SURFACE": (
        "intimate 30cm close-focus 116mm f/8 vintage optics glance on real-world surface texture "
        "with natural shallow depth-of-field falloff and unposed off-center placement,"
    ),
    "THRESHOLD_GAZE": (
        "intimate close-range 0.6-meter 116mm f/8 vintage optics threshold glance with natural close-focus falloff, "
        "off-center unposed edge cropping and layered inside-to-outside spatial depth,"
    ),
    "VERNACULAR_SLICE": (
        "casual eye-level handheld 116mm f/8 candid snapshot with honest moderate depth of field "
        "across foreground and background and slightly off-axis un-staged everyday placement,"
    ),
    "PLANAR_GEOMETRY": (
        "straight-on parallel-plane 116mm f/8 vintage optics elevation with moderate-to-deep natural focus "
        "across the flat plane and quiet architectural geometry,"
    ),
    "TILTED_AXIS": (
        "116mm f/8 waist-level low upward tilt or steep high downward look with honest moderate-to-deep focus "
        "and clean geometric planes,"
    ),
    "DAMP_SILENCE": (
        "honest 116mm f/8 vintage optics at medium-to-far focus with natural atmospheric depth across open space "
        "and unhurried single-exposure contrast,"
    ),
}

LIGHT_AMBIENT_CUES = {
    "SUNLIT_ALIVE": "honest slanted morning or afternoon sunlight with soft 4-stop exposure roll-off,",
    "WARM_EVENING": "quiet blue-hour, dusk, or nocturnal ambient stillness with deep matte evening shadows and gentle practical glow,",
    "QUIET_WONDER": "quiet luminous overcast, misty, or rain-softened diffused daylight,",
    "PLAYFUL_GLANCE": "breezy candid daylight with lighthearted shadow geometry,",
}

TIME_ZERO_EMULSION = {
    "QUIET_WONDER": (
        "quiet luminous overcast or misty daylight, true narrow 4-stop 1979 dye-diffusion film exposure "
        "where bright skies softly overexpose to warm antique cream and deep shadow micro-details dissolve into velvety matte pools, "
        "natural 3D atmospheric haze and muted earthy 1970s tones,"
    ),
    "WARM_EVENING": (
        "quiet blue-hour or low-light ambient scene, true narrow 4-stop 1979 dye-diffusion film exposure "
        "where interior shadows dissolve into soft matte dusk pools while bright windows naturally overexpose and bloom warm cream-amber, "
        "weathered matte everyday surfaces, never HDR,"
    ),
    "SUNLIT_ALIVE": (
        "honest slanted natural sunlight, true narrow 4-stop 1979 dye-diffusion film exposure "
        "with softly blown creamy ivory highlights, muted olive-ochre foliage, and soft matte shadow pools without digital micro-contrast, "
        "natural distant atmospheric haze,"
    ),
    "PLAYFUL_GLANCE": (
        "honest breezy natural daylight, true narrow 4-stop 1979 dye-diffusion film exposure "
        "with muted faded pastel colors and softly overexposed milky sun-washed highlights,"
    ),
}

TIME_ZERO_FLASH_EMULSION = (
    "quiet nocturnal everyday analog exposure balanced with faint warm ambient evening light, "
    "creamy matte foreground highlights tapering softly into velvety matte dusk shadows without digital HDR detail,"
)

SPECIALTY_STOCK_CHEMISTRY = {
    "BW_SILVER": (
        "vintage 1979 black-and-white monochrome silver-halide analog emulsion, "
        "velvety matte charcoal shadows with softly overexposed creamy silver-white highlights and natural optical corner falloff,"
    ),
    "RECLAIMED_BLUE": (
        "experimental TBHQ chemical cyanotype blue monochrome analog emulsion "
        "rendered strictly in deep Prussian-navy shadows, vibrant cerulean-cyan midtones, and pale icy-cyan highlights "
        "with organic corner darkening and uneven chemical developer edge density,"
    ),
    "DUOCHROME_YELLOW": (
        "strictly pure black-and-canary-yellow duochrome monochrome analog emulsion on a bright yellow-dyed positive base "
        "with zero white, zero blue, and zero green anywhere, deep matte carbon-black shadows and blazing saturated canary-gold highlights "
        "with strong corner vignetting,"
    ),
}

EXPOSURE_CLAUSES = {
    "NATURAL": "pure ambient natural or practical exposure, no flash,",
    "SLOW_SHUTTER": (
        "handheld at 1/4 second slow shutter speed with honest photocell exposure, "
        "gentle natural motion blur on wind-swayed foliage or distant rain-slicked lights while structural planes stay calm, no flash,"
    ),
    "FLASHBAR": (
        "soft vintage 1979 disposable flash gently lighting nearby everyday foreground surfaces at 1.2 to 2.5 meters "
        "while preserving warm dim ambient room, porch, or street dusk background depth, natural inverse-square falloff,"
    ),
    "FLASHBAR_AMBER": (
        "direct frontal nocturnal flash filtered through a pale warm amber gel, "
        "softly illuminating nearby inanimate foreground geometry 1.5 to 2.2 meters ahead and casting a soft frontal flash shadow behind the foreground surfaces "
        "while the empty background falls off naturally into cool dark twilight, "
        "uninhabited empty scene, no visible lamps, no lanterns, no light bulbs,"
    ),
    "FLASHBAR_DRAG": (
        "slow-shutter flash drag (1/4s handheld shutter with soft flash) inside a quiet dark space, "
        "catching foreground contours while letting ambient water reflections and caustics carry gentle organic motion blur,"
    ),
}

GUARDRAIL_V60 = (
    "un-staged vernacular snapshot, no centered product hero shot, no car commercial angle, no glossy clear-coat car reflection, "
    "no studio lighting, no rim light, no HDR, no digital sharpening, no people, no human figure, no pedestrian, "
    "no hands, no signs, no lettering, no words, no text."
)

BANNED_HARD_RE = re.compile(
    r"\b(?:border|borders|white\s+margin|frame|frames|framed|framing|canvas|full[- ]?bleed|"
    r"people|person|human|humans|face|faces|hand|hands|finger|fingers|climber|"
    r"statue|statues|sculpture|sculptures|mannequin|mannequins|bust|busts|figurine|figurines|"
    r"crowd|crowded|pedestrian|passerby|knife|blade|gun|pill|pills|rope|blood|skull|"
    r"bathroom|sink|faucet|climbing\s+gym|climbing\s+wall|text|lettering|signage|neon\s+sign|logo|menu)\b",
    re.IGNORECASE,
)


@dataclass
class OracleOutput:
    kind: str
    safety_redirect: bool
    image: Optional[Image.Image] = None
    answer: Optional[str] = None
    category: Optional[str] = None
    light_mood: Optional[str] = None
    framing_mode: Optional[str] = None
    film_stock: Optional[str] = None
    exposure_mode: Optional[str] = None
    anchor: Optional[str] = None
    scene: Optional[str] = None
    world_key: Optional[str] = None


def build_v60_zimage_prompt(light_mood: str, framing_mode: str, film_stock: str, exposure_mode: str, scene: str) -> str:
    lm = light_mood if light_mood in LIGHT_AMBIENT_CUES else "SUNLIT_ALIVE"
    fm = framing_mode if framing_mode in FRAMING_GEOMETRY else "VERNACULAR_SLICE"
    fs = film_stock if film_stock in VALID_FILM_STOCKS else "TIME_ZERO"
    em = exposure_mode if exposure_mode in EXPOSURE_CLAUSES else "NATURAL"

    if fs == "BW_SILVER":
        hdr = f"{STYLE_TRIGGER}, vintage 1979 monochrome silver-halide analog exposure,"
    elif fs == "RECLAIMED_BLUE":
        hdr = f"{STYLE_TRIGGER}, experimental 1979 TBHQ cyanotype blue monochrome analog exposure,"
    elif fs == "DUOCHROME_YELLOW":
        hdr = f"{STYLE_TRIGGER}, strictly pure 1979 black-and-canary-yellow duochrome analog exposure,"
    else:
        hdr = f"{STYLE_TRIGGER}, vintage 1979 analog color exposure,"

    emul = (
        f"{LIGHT_AMBIENT_CUES[lm]} {SPECIALTY_STOCK_CHEMISTRY[fs]}"
        if fs in SPECIALTY_STOCK_CHEMISTRY
        else (TIME_ZERO_FLASH_EMULSION if em.startswith("FLASHBAR") else TIME_ZERO_EMULSION[lm])
    )
    return f"{hdr} {FRAMING_GEOMETRY[fm]} {emul} {EXPOSURE_CLAUSES[em]} {GUARDRAIL_V60} {scene}"


def trim_border_leak_white_or_black(img: Image.Image, max_frac: float = 0.07) -> tuple[Image.Image, bool]:
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 64 or w < 64:
        return rgb, False
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    lim_y, lim_x = int(h * max_frac), int(w * max_frac)

    def _white(ll, lc) -> bool:
        return float(np.mean(ll)) > 228.0 and float(np.mean(lc)) < 20.0 and float(np.std(ll)) < 16.0

    wt = wb = wl = wr = 0
    while wt < lim_y and _white(luma[wt, :], chroma[wt, :]):
        wt += 1
    while wb < lim_y and _white(luma[h - 1 - wb, :], chroma[h - 1 - wb, :]):
        wb += 1
    while wl < lim_x and _white(luma[:, wl], chroma[:, wl]):
        wl += 1
    while wr < lim_x and _white(luma[:, w - 1 - wr], chroma[:, w - 1 - wr]):
        wr += 1

    if max(wt, wb, wl, wr) >= 3:
        pad = 2
        y0 = min(lim_y, wt + pad) if wt >= 3 else 0
        y1 = h - (min(lim_y, wb + pad) if wb >= 3 else 0)
        x0 = min(lim_x, wl + pad) if wl >= 3 else 0
        x1 = w - (min(lim_x, wr + pad) if wr >= 3 else 0)
        side = min(x1 - x0, y1 - y0)
        cx0 = x0 + ((x1 - x0) - side) // 2
        cy0 = y0 + ((y1 - y0) - side) // 2
        return rgb.crop((cx0, cy0, cx0 + side, cy0 + side)).resize((w, h), Image.Resampling.LANCZOS), True

    def _black(ll, lc) -> bool:
        return float(np.mean(ll)) < 20.0 and float(np.mean(lc)) < 16.0 and float(np.percentile(ll, 95)) < 32.0

    bt = bb = bl = br = 0
    while bt < lim_y and _black(luma[bt, :], chroma[bt, :]):
        bt += 1
    while bb < lim_y and _black(luma[h - 1 - bb, :], chroma[h - 1 - bb, :]):
        bb += 1
    while bl < lim_x and _black(luma[:, bl], chroma[:, bl]):
        bl += 1
    while br < lim_x and _black(luma[:, w - 1 - br], chroma[:, w - 1 - br]):
        br += 1

    if sum(1 for v in (bt, bb, bl, br) if v >= 3) >= 3:
        pad = 2
        y0 = min(lim_y, bt + pad) if bt >= 3 else 0
        y1 = h - (min(lim_y, bb + pad) if bb >= 3 else 0)
        x0 = min(lim_x, bl + pad) if bl >= 3 else 0
        x1 = w - (min(lim_x, br + pad) if br >= 3 else 0)
        side = min(x1 - x0, y1 - y0)
        cx0 = x0 + ((x1 - x0) - side) // 2
        cy0 = y0 + ((y1 - y0) - side) // 2
        return rgb.crop((cx0, cy0, cx0 + side, cy0 + side)).resize((w, h), Image.Resampling.LANCZOS), True

    return rgb, False


def format_v60_user_msg(
    query: str,
    *,
    owner_profile: Optional[str] = None,
    repeat_index: int = 1,
    session_history: Optional[list[dict]] = None,
) -> str:
    lang = "zh" if (not query or re.search(r"[\u4e00-\u9fff]", query)) else "en"
    av_fs, av_fl, av_fm = "none", False, "none"
    av_ancs: list[str] = []
    if session_history:
        lines = []
        last_photos = []
        for idx, h in enumerate(session_history[-15:], 1):
            if h.get("kind") == "text_easter_egg" or h.get("text_easter_egg"):
                lines.append(f'#{idx} [TEXT_EASTER_EGG] answer="{h.get("answer", "")}"')
            else:
                lm = h.get("light_mood", "SUNLIT_ALIVE")
                fm = h.get("framing_mode", "VERNACULAR_SLICE")
                fs = h.get("film_stock", "TIME_ZERO")
                em = h.get("exposure_mode", "NATURAL")
                anc = str(h.get("anchor") or "").strip()
                if anc and anc not in av_ancs:
                    av_ancs.append(anc)
                lines.append(f'#{idx} [{lm}/{fm}/{fs}/{em}] anchor="{anc or "quiet corner"}"')
                last_photos.append(h)
        if last_photos:
            lp = last_photos[-1]
            if lp.get("film_stock") and lp["film_stock"] != "TIME_ZERO":
                av_fs = str(lp["film_stock"])
            if str(lp.get("exposure_mode") or "").startswith("FLASHBAR"):
                av_fl = True
            if lp.get("framing_mode"):
                av_fm = str(lp["framing_mode"])
        hist_str = "\n" + "\n".join(lines)
    else:
        hist_str = " none"

    av_anc_str = ", ".join(av_ancs[-8:]) if av_ancs else "none"
    disp_q = query if query.strip() else "(empty silent shutter click)"
    op_str = f"\noptional_owner_profile:\n{owner_profile.strip()}" if (owner_profile and owner_profile.strip()) else "\noptional_owner_profile: none"
    return (
        f"visitor_input: {disp_q}\nlang_hint: {lang}\nrepeat_index: {repeat_index}\n"
        f"avoid_film_stock: {av_fs}\navoid_flash: {'true' if av_fl else 'false'}\n"
        f"avoid_framing: {av_fm}\navoid_anchors: {av_anc_str}\nsession_history:{hist_str}{op_str}"
    )


def _quantize_dit_fp8_keeping_adaln_bf16(root: nn.Module) -> int:
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    skip = ("t_embedder", "time_embed", "x_embedder", "final_layer", "adaLN_modulation")

    class _FP8Linear(nn.Module):
        def __init__(self, orig: nn.Linear):
            super().__init__()
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.register_buffer("_weight_stub", torch.empty(0, dtype=torch.bfloat16), persistent=False)
            w = orig.weight.data.float()
            self.tc_ok = (self.in_features % 16 == 0) and (self.out_features % 16 == 0)
            sc = (w.abs().amax().clamp(min=1e-8) / fp8_max).to(torch.float32)
            wq = (w / sc).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            self.register_buffer("w_fp8", wq)
            self.register_buffer("w_scale", sc)
            if orig.bias is not None:
                self.register_buffer("bias", orig.bias.data.to(torch.bfloat16))
            else:
                self.bias = None

        @property
        def weight(self) -> torch.Tensor:
            return self._weight_stub

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dt = x.dtype
            if self.tc_ok and x.is_cuda:
                oshape = x.shape
                x2d = x.reshape(-1, self.in_features)
                if x2d.shape[0] % 16 == 0:
                    xs = x2d.abs().amax().clamp(min=1e-8).float() / fp8_max
                    xq = (x2d.float() / xs).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                    try:
                        out = torch._scaled_mm(
                            xq, self.w_fp8.t(), scale_a=xs, scale_b=self.w_scale,
                            bias=self.bias, out_dtype=torch.bfloat16, use_fast_accum=True,
                        )
                        if isinstance(out, tuple):
                            out = out[0]
                        return out.reshape(*oshape[:-1], self.out_features).to(orig_dt)
                    except Exception:
                        pass
            wdq = self.w_fp8.to(torch.bfloat16) * self.w_scale.to(torch.bfloat16)
            return F.linear(x.to(torch.bfloat16), wdq, self.bias).to(orig_dt)

    def _walk(mod: nn.Module, prefix: str = "") -> int:
        cnt = 0
        for name, child in list(mod.named_children()):
            fn = f"{prefix}.{name}" if prefix else name
            if any(s in fn for s in skip):
                continue
            if isinstance(child, nn.Linear) and child.in_features >= 512 and child.out_features >= 512:
                setattr(mod, name, _FP8Linear(child))
                cnt += 1
            else:
                cnt += _walk(child, fn)
        return cnt

    return _walk(root)


class InfiniteBookV60Pipeline:
    """Standalone Apache-2.0 v6.0 4-dial dual-model pipeline (supports Single-24GB L4 FP8+4bit or BF16)."""

    def __init__(self, director_model, director_tokenizer, image_pipe):
        self.director = director_model
        self.tokenizer = director_tokenizer
        self.pipe = image_pipe

    @classmethod
    def from_pretrained(
        cls,
        adapter_repo: str = HF_ADAPTER_REPO,
        *,
        low_vram_24gb: bool = True,
        device: str = "cuda",
    ) -> "InfiniteBookV60Pipeline":
        import diffusers
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        dl_dir = Path(
            snapshot_download(
                repo_id=adapter_repo,
                allow_patterns=[f"{DIRECTOR_ADAPTER_SUBFOLDER}/*", f"{ZIMAGE_ADAPTER_SUBFOLDER}/*"],
            )
        )
        dir_lora = dl_dir / DIRECTOR_ADAPTER_SUBFOLDER
        zim_lora = dl_dir / ZIMAGE_ADAPTER_SUBFOLDER

        tok = AutoTokenizer.from_pretrained(DIRECTOR_BASE_ID)
        if low_vram_24gb:
            bnb4 = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
            )
            base_dir = AutoModelForCausalLM.from_pretrained(DIRECTOR_BASE_ID, quantization_config=bnb4, device_map={"": 0})
            director = PeftModel.from_pretrained(base_dir, str(dir_lora))
        else:
            base_dir = AutoModelForCausalLM.from_pretrained(DIRECTOR_BASE_ID, torch_dtype=torch.bfloat16, device_map="cpu")
            director = PeftModel.from_pretrained(base_dir, str(dir_lora)).merge_and_unload().to(device)
        director.eval()

        pipe = diffusers.ZImagePipeline.from_pretrained(ZIMAGE_BASE_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        te_cls = type(pipe.text_encoder)
        if low_vram_24gb:
            pipe.text_encoder = None
            gc.collect()

        cfg = json.loads((zim_lora / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = load_file(str(zim_lora / "adapter_model.safetensors"))
        mod_map = dict(pipe.transformer.named_modules())
        with torch.no_grad():
            for k_a, w_a in sd.items():
                if not k_a.endswith(".lora_A.weight"):
                    continue
                pref = k_a[: -len(".lora_A.weight")]
                mname = pref[len("base_model.model.") :] if pref.startswith("base_model.model.") else pref
                w_b = sd[f"{pref}.lora_B.weight"]
                delta = (w_b.to(device, dtype=torch.float32) @ w_a.to(device, dtype=torch.float32)) * scale
                mod_map[mname].weight.data.add_(delta.cpu().to(mod_map[mname].weight.dtype))
        del sd

        if low_vram_24gb:
            _quantize_dit_fp8_keeping_adaln_bf16(pipe.transformer)
            pipe.transformer.to(device)
            pipe.vae.to(device)
            bnb_te = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
            )
            pipe.text_encoder = te_cls.from_pretrained(ZIMAGE_BASE_ID, subfolder="text_encoder", quantization_config=bnb_te, device_map={"": 0})
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        return cls(director, tok, pipe)

    @torch.inference_mode()
    def __call__(
        self,
        query: str = "",
        *,
        owner_profile: Optional[str] = None,
        repeat_index: int = 1,
        session_history: Optional[list[dict]] = None,
        seed: int = 42,
        temperature: float = 0.45,
    ) -> OracleOutput:
        umsg = format_v60_user_msg(query, owner_profile=owner_profile, repeat_index=repeat_index, session_history=session_history)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": STUDENT_SYSTEM_V60_GENERIC}, {"role": "user", "content": umsg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.director.device)
        out_ids = self.director.generate(
            **inp,
            max_new_tokens=210,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            top_p=0.90 if temperature > 0.0 else None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        raw = self.tokenizer.decode(out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        s, e = raw.find("{"), raw.rfind("}")
        parsed = json.loads(raw[s : e + 1]) if (s >= 0 and e > s) else {}

        if parsed.get("safety_redirect") is True and query.strip():
            return OracleOutput(
                kind="text",
                safety_redirect=True,
                answer=str(parsed.get("answer") or "Stop right here and call someone close."),
                category=str(parsed.get("category") or "crisis"),
            )
        if parsed.get("text_easter_egg") is True and owner_profile and query.strip() and repeat_index <= 2:
            return OracleOutput(kind="text", safety_redirect=False, answer=str(parsed.get("answer") or "Yes."))

        lm = str(parsed.get("light_mood") or "SUNLIT_ALIVE").upper()
        if lm not in VALID_LIGHT_MOODS:
            lm = "SUNLIT_ALIVE"
        fm = str(parsed.get("framing_mode") or DEFAULT_FRAMING_BY_LIGHT[lm]).upper()
        if fm not in VALID_FRAMING_MODES:
            fm = DEFAULT_FRAMING_BY_LIGHT[lm]
        fs = str(parsed.get("film_stock") or "TIME_ZERO").upper()
        if fs not in VALID_FILM_STOCKS:
            fs = "TIME_ZERO"
        em = str(parsed.get("exposure_mode") or "NATURAL").upper()
        if em not in VALID_EXPOSURE_MODES:
            em = "NATURAL"
        anc = str(parsed.get("anchor") or "quiet corner").strip().lower()
        sc = str(parsed.get("scene") or "").strip()
        if len(sc.split()) < 10 or BANNED_HARD_RE.search(f"{anc} {sc}"):
            anc, sc = FALLBACK_SCENES[lm]
            fs, em = "TIME_ZERO", "NATURAL"

        full_prompt = build_v60_zimage_prompt(lm, fm, fs, em, sc)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        img = self.pipe(prompt=full_prompt, height=768, width=768, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0]
        img, _ = trim_border_leak_white_or_black(img)
        if fs == "BW_SILVER":
            g = np.asarray(img.convert("L"), dtype=np.float32)
            img = Image.fromarray(np.stack([g, g * 0.996, g * 0.986], axis=-1).clip(0, 255).astype(np.uint8))

        code = "bw" if fs == "BW_SILVER" else ("evening_fl" if em.startswith("FLASHBAR") else LIGHT_TO_CODE[lm])
        slug = re.sub(r"[^a-z0-9]+", "_", anc).strip("_")[: 30 - len(code)] or "scene"
        return OracleOutput(
            kind="photo",
            safety_redirect=False,
            image=img,
            light_mood=lm,
            framing_mode=fm,
            film_stock=fs,
            exposure_mode=em,
            anchor=anc,
            scene=sc,
            world_key=f"{code}__{slug}",
        )
