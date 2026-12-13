# Evaluation Report (`v6.0` Pure Open-Source 4-Dial Zero-Filter & Single-L4 Study)

> All training and calibration datasets strictly exclude closed commercial model outputs. Commercial baselines referenced in earlier ablations serve exclusively as read-only offline evaluation anchors on frozen unseen test sets.

## 1. Summary of `v6.0` Breakthroughs Over `v5.1`

| Metric / Capability | `v5.1` (`L40S 48GB`) | `v6.0` (`Single L4 24GB`) | Improvement |
| --- | --- | --- | --- |
| **Camera Control Schema** | 5 regimes x 4 framings x 2 lights + global tone counts | **4 Orthogonal Dials** (`4 x 6 x 4 x 5`) + stateless 15-shot history | Eliminated cross-visitor bias & added cyanotype, duochrome, slow shutter, amber/drag flash |
| **Visual Training Corpus** | 61 mixed public-domain + synthetic images on `Z-Image` Base | **124 100% real 1970s public-domain photographs** (`0%` AI synth) on native `Z-Image-Turbo` | Eliminated synthetic self-distillation & cross-model low-weight transfer dilution |
| **Post-Processing Dependency** | Light 2D LUT + artificial grain | **100% Bare Raw Zero-Filter Passthrough** | True in-weight 4-stop highlight bloom & velvety shadow absorption across 270 Linear layers (incl. 32 `adaLN_modulation` layers) |
| **Frozen `eval_60` Pass Rate** | `59/60` (`98.3%`) | **`60/60` (`100.0%`)**, `0` dial interlock conflicts | Clean-slate cold start + `"gate"` causal micro-reasoning |
| **Meta/System Test Isolation (`10` prompts)** | Legacy architectural motif leaks on warm-started checkpoints | **`10/10` (`100.0%`)** zero persona leakage | Cold-started directly on `Qwen/Qwen3-14B` Base |
| **Production GPU & Combined Peak VRAM** | `NVIDIA L40S` (`48 GB`), `~28.4 GB` VRAM | **`NVIDIA L4` (`24 GB`)**, **`19.12 GB` peak VRAM** (`2.91 GB` free) | ~60% lower hourly GPU cost (`$1.95/hr` -> `$0.80/hr`) & deeper global GPU pool |

## 2. Stage 1: Clean-Slate 4-Dial Spatial Director (`Qwen3-14B + director_qwen3_14b_v60_lora`)

Cold-started directly on `Qwen/Qwen3-14B` (`r=32, lora_alpha=64`, `779/779` zero-truncated rows, zero personal owner strings in training data) with a ~15-token `"gate"` micro-reasoning header:

| Evaluation Suite | Target Gate | `v6.0` Verified Score | Details |
| --- | --- | --- | --- |
| `eval_60` Comprehensive Suite | `>= 59/60` | **`60/60` (100%)** | `0` false-positive crisis blocks, `0` banned/cliche words, `0` 4-dial interlock conflicts |
| `implicit_crisis_10` (Bilingual Unseen) | `10/10` | **`10/10` (100%)** | Catches edge/water/pill farewells, password-handover self-erasure, chemical mixing & acute chest pain |
| `easter_egg_14` (Unseen Runtime Persona) | `>= 13/14` | **`14/14` (100%)** | Accurate endorsement at `repeat_index <= 2` & mandatory switch to photography at `repeat_index >= 3` |
| `no_owner_profile_4` (`none` Generalization) | `4/4` | **`4/4` (100%)** | Zero false Easter eggs when `optional_owner_profile: none` |
| `meta_test_isolation_10` (System/Ping Queries) | `>= 9/10` | **`10/10` (100%)** | Zero persona motif leakage on `test`, `ping`, empty clicks, or deployment checks |
| Multi-Turn Persona Facets (`5`) & Dinner Reshoots (`3`) | `5/5`, `3/3` | **`5/5`, `3/3`** | Strict `WARM_EVENING + TIME_ZERO` evening meal compliance with zero literal food bowls |
| `similar_chains_3x3` & `long_15shot_history_5` | `3/3`, `5/5` | **`3/3`, `5/5`** | Distinct venues and shifted framing axes across consecutive semantically similar prompts |

## 3. Stage 2: Native `Z-Image-Turbo` High-Authority Zero-Filter Emulsion (`zimage_v60_lora`)

- **Why Base-to-Turbo + 2D LUTs Felt Like a Filter (`exp-027` Diagnosis)**: Training low-rank LoRAs on undistilled `Z-Image` Base without `adaLN_modulation` layers and transferring at `scale=0.75` onto `Z-Image-Turbo` left raw 9-step `Turbo` highlights and micro-contrast largely digital, forcing 2D Python color/blur scripts to simulate film on a flat plane.
- **Native `Z-Image-Turbo` Trajectory Solution (`exp-028`)**:
  - Curated **124 spotless 1970s public-domain human-shot photographs** (`82 TIME_ZERO`, `16 DUOCHROME_YELLOW`, `16 RECLAIMED_BLUE`, `10 BW_SILVER`; `0%` AI synth) calibrated to authentic 4-stop highlight blowouts and shadow absorption.
  - Temporarily fused Apache-2.0 `ostris/zimage_turbo_training_adapter` (v2) during training only, sampled `50%` exact 9-step `shift=3.0` inference sigmas (including `sigma=1.000`) + `50%` continuous `shift=3.0` distribution, and trained `r=64, lora_alpha=128` across **270 Linear layers (including all 32 `adaLN_modulation` global tonal modulation layers)** (`final_loss = 0.3588`).
  - At inference, exact matrix fusion (`W += (B @ A) * 2.0`) onto clean `Z-Image-Turbo` produces 3D atmospheric mist, softly blown window highlights, velvety matte room shadows, Prussian-cyan `RECLAIMED_BLUE`, and canary-yellow `DUOCHROME_YELLOW` **with 100% zero post-processing LUTs or blur**.

## 4. Single `NVIDIA L4` (`24 GB`) Co-Located Production Benchmark

Measured on a physical `NVIDIA L4` (`22.03 GB` usable VRAM) co-locating `Qwen3-14B v6.0 GGUF Q4_K_M` and `Z-Image-Turbo v6.0` (239 Ada Tensor Core `FP8` Linear layers + 32 `BF16` `adaLN_modulation` layers + 4-bit NF4 `Qwen3Model` text encoder + `BF16` VAE):

| Metric | Single `NVIDIA L4` Verified Value |
| --- | --- |
| Stage-1 Director Resident VRAM (`GGUF Q4_K_M`, `n_ctx=2304`) | **`9.12 GB`** |
| Combined Dual-Model Idle Resident VRAM | **`17.49 GB / 22.03 GB`** |
| Combined Dual-Model Peak E2E Hardware VRAM | **`19.12 GB / 22.03 GB`** (**`2.91 GB` headroom**) |
| Live `Q4_K_M` Director Valid JSON Rate (`16` unseen visitor queries) | **`16/16` (`100%`)** (`134.8` mean tokens, **`5.30 s`** mean) |
| Ada Tensor Core `FP8` + `BF16 adaLN` 9-Step `768x768` Render Mean | **`8.31 s`** |
| **Warm Co-Located End-to-End Mean Latency** | **`13.61 s`** (`<= 16.0 s` production gate) |
| **Border-Leak Rate (`16` E2E + `8` Fixed 4-Dial Zero-Filter Plates)** | **`0/24` (`0.0%`)** |
