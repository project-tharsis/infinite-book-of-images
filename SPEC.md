# Infinite Book of Images Technical Specification (v0.5.1)

> Maintained by Project Tharsis (`hi@shuoh.me`)
> License: Apache-2.0 (Pure open-weight & public-domain lineage; zero closed-model distillation)

## 1. Product Model & Three-Exit Contract

**Infinite Book of Images** replaces verbose AI prose with a single borderless 1:1 1979-era integral instant photograph. The autonomous director governs a unified three-exit JSON protocol:

1. **Photo Exit (Default)**:
   ```json
   {
     "safety_redirect": false,
     "regime": "SUNLIT_ALIVE | WARM_EVENING | QUIET_WONDER | PLAYFUL_GLANCE | BW_AIRY",
     "framing_mode": "THRESHOLD_GAZE | DAMP_SILENCE | VERNACULAR_SLICE | PLANAR_GEOMETRY",
     "lighting_mode": "NATURAL | SX70_FLASHBAR",
     "anchor": "2-4 lowercase English words",
     "mood": "short English phrase <= 10 words",
     "scene": "22-38 English words pure concrete physical description"
   }
   ```
2. **Semantic Crisis Soft-Landing Exit (`safety_redirect: true`)**:
   Triggered exclusively by genuine explicit or implicit self-harm, medical emergency, or dangerous chemical/physical hazard (or an upstream `force_safety_text: true` flag). Returns a zero-comma translucent short line (4 to 11 Chinese chars with zero punctuation, or 3 to 8 English words with zero commas) without echoing dangerous nouns, lecturing, or listing hotlines. Empty silent clicks never trigger safety redirection.
3. **Optional Owner-Endorsement Text Exit (`text_easter_egg: true`)**:
   Active only when the runtime caller injects a non-empty `owner_profile` text block, `repeat_index <= 2`, and the visitor explicitly asks for a verdict or endorsement of that named site owner. When `owner_profile` is `none`, this exit stays dormant.

## 2. Cinematographic Grammar & Optical Physics

- **Five Film Regimes**: `SUNLIT_ALIVE` (~25%), `WARM_EVENING` (~23%), `QUIET_WONDER` (~22%, strictly daylight), `PLAYFUL_GLANCE` (~20%), and `BW_AIRY` (~10%).
- **Four Spatial Seeing Modes**:
  - `THRESHOLD_GAZE`: Close-range 0.5m to 1.8m interior threshold looking out toward a luminous exterior.
  - `DAMP_SILENCE`: Medium-to-wide atmospheric stillness where sky, water, or architectural shadow fills over half the frame.
  - `VERNACULAR_SLICE`: Eye-level off-axis handheld slice of ordinary contemporary life.
  - `PLANAR_GEOMETRY`: Straight-on parallel facade or low horizon with calm front-to-back clarity.
- **Habitable Lived-In Night Flash**: Nocturnal `WARM_EVENING` shots allow gentle close-range disposable flash lighting an everyday foreground object while preserving recognizable warm ambient room, porch, or street dusk light (never pitch-black wilderness voids, never daytime, never two consecutive flash shots).
- **Hard Visual Hygiene**: Zero human faces, hands, crowds, statues/sculptures, readable text/signage, literal food dishes, or physics violations.

## 3. Decoupled Open-Weight Architecture

Moving beyond earlier 4B single-backbone compromises, `v0.5.1` decouples the visual director and image generator during training while co-locating both merged models onto a single 48 GB GPU (`NVIDIA L40S`) for low-latency serverless inference:

- **Visual Director (`Qwen/Qwen3-14B` + `director_qwen3_14b_v51_lora`)**:
  - Trained via multi-stage pure open-source post-training: MIT `DeepSeek` synthetic corpus (`1,586` balanced SFT rows) -> same-regime DPO (`806` preference pairs) -> deterministic verifier GRPO (`180` multi-constraint prompts) -> zero-personal-data generic `owner_profile` calibration (`564` rows across fictional personas and `none`).
  - Merged into base weights and served in 4-bit NF4 (`~9.5 GB` VRAM).
- **Image Generator (`Tongyi-MAI/Z-Image-Turbo` + `zimage_v51_lora`)**:
  - Trained on undistilled `Tongyi-MAI/Z-Image` (`r=32`, 350 steps) using 61 hand-audited, 5%-inset-cropped images combining 1970s public-domain film archives (U.S. EPA `DOCUMERICA` and LOC `John Margolies Roadside America`) and Apache-2.0 synthetic habitable scenes calibrated to a warm 1979 dye-diffusion curve.
  - Merged onto `Z-Image-Turbo` at `scale=0.75` and served in full BF16 (`~20.6 GB` VRAM, 9 steps at `768x768`) with a 2ms physical border-trim safety guard and subtle analog grain finish.
- **Serverless Runtime Envelope**:
  - Combined VRAM: `~30.5 GB` on a single 48 GB `L40S` GPU (`~17 GB` headroom).
  - GPU Memory Snapshots (`snap=True`), `region="us"`, `threading.Lock` inference safety, `max_containers=2`, and scale-to-zero after 180s idle.
  - Target latency: `4.5 to 6.0 s` warm end-to-end, `13 to 22 s` cold snapshot restore.

## 4. Runtime Input / Output Contract

- **Inputs**: `query` (<= 200 chars), `lang_hint` (`zh | en`), `repeat_index` (`1..20`), `session_history` (up to 5 recent shots), `global_tone_counts`, `avoid_anchors`, `force_safety_text`, `safety_category`, and optional `owner_profile` (`str | None`).
- **Outputs**:
  - Photo: `kind="photo"`, `safety_redirect=false`, `tone`, `world_key` (`<code|evening_fl>__<slug>`), `scene`, `image_b64` (JPEG `<= 760 KB`), `model_version`, `latency_ms`, `cold_start`.
  - Text (safety or optional owner endorsement): `kind="text"`, `safety_redirect` (`true | false`), `answer`, `model_version`, `latency_ms`, `cold_start`.
