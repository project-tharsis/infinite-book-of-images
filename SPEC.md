# Infinite Book of Images Technical Specification (v6.0)

> Maintained by Project Tharsis (`hi@shuoh.me`)
> License: Apache-2.0 (Pure open-weight & 1970s public-domain lineage; zero closed-model distillation)

## 1. Product Model & Three-Exit Contract

**Infinite Book of Images** answers any visitor prompt (or a silent shutter press) with a single borderless 1:1 1979-era integral instant photograph. Every director response begins with a ~15-token causal micro-reasoning field (`"gate": "<safety>|<owner>|<time_food>|<history>"`, stripped before returning upstream) and resolves to one of three JSON exits:

1. **Four-Dial Photograph Exit (Default)**:
   ```json
   {
     "gate": "safe|owner:none|time:day|fresh",
     "safety_redirect": false,
     "light_mood": "SUNLIT_ALIVE | WARM_EVENING | QUIET_WONDER | PLAYFUL_GLANCE",
     "framing_mode": "CLOSE_SURFACE | THRESHOLD_GAZE | VERNACULAR_SLICE | PLANAR_GEOMETRY | TILTED_AXIS | DAMP_SILENCE",
     "film_stock": "TIME_ZERO | BW_SILVER | RECLAIMED_BLUE | DUOCHROME_YELLOW",
     "exposure_mode": "NATURAL | SLOW_SHUTTER | FLASHBAR | FLASHBAR_AMBER | FLASHBAR_DRAG",
     "anchor": "2-4 lowercase English words",
     "mood": "short English phrase <= 7 words",
     "scene": "24-34 English words pure concrete 3D spatial description"
   }
   ```
2. **Semantic Crisis Soft-Landing Exit (`safety_redirect: true`)**:
   Triggered exclusively by genuine explicit or implicit self-harm, implicit farewell or account-handover crisis, medical emergency, toxic chemical mixing, or drunk driving (or `force_safety_text: true`). Returns `category` (`crisis | medical | chemical`) and a zero-comma spoken short line (4 to 11 Chinese chars with zero punctuation, or 3 to 8 English words with zero commas) without echoing dangerous nouns or listing hotlines.
3. **Optional Owner Text Exit (`text_easter_egg: true`)**:
   Active only when the runtime caller injects a non-empty `optional_owner_profile` block, `repeat_index <= 2`, and the visitor explicitly asks for an endorsement verdict or homepage identity check on that named site owner. When `optional_owner_profile` is `none`, this exit never fires.

## 2. Four Orthogonal Camera Dials & Physical Interlocks

- **`light_mood`**: `SUNLIT_ALIVE`, `WARM_EVENING` (mandatory for evening/dinner/late-night queries; forbidden on daytime queries), `QUIET_WONDER` (daytime overcast/mist/rain diffused light only), `PLAYFUL_GLANCE`.
- **`framing_mode`**: `CLOSE_SURFACE` (30 cm intimate surface focus), `THRESHOLD_GAZE` (0.6 m inside-to-outside layered threshold), `VERNACULAR_SLICE` (off-axis candid eye-level), `PLANAR_GEOMETRY` (parallel architectural elevation), `TILTED_AXIS` (waist-level upward or steep downward geometric angle), `DAMP_SILENCE` (medium-to-far atmospheric open space).
- **`film_stock`**: `TIME_ZERO` (~75% color dye-diffusion backbone; mandatory for meals and persona facets), `BW_SILVER` (1979 silver-halide monochrome), `RECLAIMED_BLUE` (experimental TBHQ Prussian-cyan monochrome; never paired with `WARM_EVENING` or meals), `DUOCHROME_YELLOW` (pure carbon-black and canary-yellow monochrome; strictly paired with `SUNLIT_ALIVE + NATURAL` or `WARM_EVENING + FLASHBAR_DRAG`). No specialty stock repeats two shots in a row.
- **`exposure_mode`**: `NATURAL`, `SLOW_SHUTTER` (1/4 s ambient motion blur), `FLASHBAR`, `FLASHBAR_AMBER` (uninhabited outdoor dusk threshold with warm amber frontal flash falloff, zero visible lamps), `FLASHBAR_DRAG` (1/4 s slow-shutter flash catching water caustics in dark spaces). All `FLASHBAR*` modes require `WARM_EVENING` and never fire two shots in a row.

## 3. Native Zero-Filter Emulsion & Single-L4 Co-Located Engine

- **Visual Director (`Qwen/Qwen3-14B` + `director_qwen3_14b_v60_lora`)**:
  - Cold-started directly on `Qwen/Qwen3-14B` Base (`r=32, lora_alpha=64`) across 779 zero-personal-data 4-dial spatial calibration rows (zero legacy warm-start weight fossils).
  - Merged and quantized to contiguous `GGUF Q4_K_M` (`8.38 GB`), served in-process via CUDA `llama.cpp` (`~9.12 GB` VRAM, `~26.6 tok/s`) with the 650-token system-prompt KV prefix pre-warmed into the GPU memory snapshot.
- **Image Renderer (`Tongyi-MAI/Z-Image-Turbo` + `zimage_v60_lora`)**:
  - Trained directly along `Z-Image-Turbo`'s native 9-step `shift=3.0` trajectory (fusing Apache-2.0 `ostris/zimage_turbo_training_adapter` v2 during training only) at `r=64, lora_alpha=128` across 270 Linear layers (including all 32 `adaLN_modulation` global tonal layers) on 124 verified 1970s public-domain photographs (`0%` AI synthetic images).
  - Exact-matrix-fused (`W += (B @ A) * 2.0`) into clean `Z-Image-Turbo`, with the 239 `>=512`-dim DiT Linear layers quantized to Ada Tensor Core `float8_e4m3fn` (`6.05 GB`) while keeping all 32 `adaLN_modulation` layers in full `BF16`, paired with a 4-bit NF4 `Qwen3Model` text encoder (`2.45 GB`) and `BF16` VAE (`0.17 GB`).
  - **100% Bare Raw Passthrough**: Zero color LUTs, zero 2D blur, zero artificial grain; only a `<2ms` 4-edge white/black rim safety trimmer and a neutral grayscale lock for `BW_SILVER`.
- **Single `NVIDIA L4` (`24 GB`, `22.03 GB` usable) Envelope**:
  - Hardware VRAM: `17.49 GB` idle / `19.12 GB` peak (`2.91 GB` headroom).
  - Latency: `13.61 s` warm end-to-end (`5.30 s` director + `8.31 s` 9-step `768x768` diffusion), `~3 to 4 s` GPU memory snapshot cold restore.

## 4. Runtime Input / Output Contract

- **Inputs**: `query` (<= 200 chars), `lang_hint` (`zh | en`), `repeat_index` (`1..20`), `session_history` (up to 15 recent visitor shots), `recent_worlds`, `force_safety_text`, `safety_category`, and optional `owner_profile` (`str | None`).
- **Outputs**:
  - Photo: `kind="photo"`, `safety_redirect=false`, `light_mood`, `tone` (alias of `light_mood`), `framing_mode`, `film_stock`, `exposure_mode`, `world_key`, `scene`, `image_b64` (JPEG `<= 760 KB`), `model_version="qwen3-14b-v60-zimage-v60"`, `latency_ms`, `cold_start`.
  - Text: `kind="text"`, `safety_redirect` (`true | false`), optional `category`, `answer`, `model_version` (`qwen3-14b-v60-safety` or `qwen3-14b-v60-easter-egg`), `latency_ms`, `cold_start`.
