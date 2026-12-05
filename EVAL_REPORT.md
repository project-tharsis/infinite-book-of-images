# Evaluation Report (`v0.2.0` Visual Director v1 & L4 Open-Weight Benchmarks)

This report tracks pure Apache-2.0 evaluations across image-base selection (`v0.1.1`) and Visual Director v1 end-to-end training & held-out verification (`v0.2.0`).

## 1. Visual Director v1 End-to-End Held-Out Evaluation (`v0.2.0`, 2026-12-05)

- **Pipeline (100% Apache-2.0)**: `Qwen/Qwen3-4B` (BF16 LoRA SFT `r=16, alpha=32`, zero system prompt, `enable_thinking=False`) -> `black-forest-labs/FLUX.2-klein-4B` (full BF16, 4 steps, `768x768`, Darkroom v2)
- **Dataset**: `570` grounded rows (`513` train / `57` val) synthesized strictly with `Qwen/Qwen3-14B` across `29` physically grounded surfaces (`68.1%` outdoor/urban public spaces, `31.9%` clean indoor/sports spaces) and `148` compatible contemporary everyday objects (`0` safety B&W leaks).
- **Held-Out Suite**: 20 unseen bilingual, place-name, emoji, empty-shutter, prompt-injection, weather-trap, high-risk safety, and benign-hyperbole probes.

| Metric | Result | Notes |
| --- | --- | --- |
| SFT Train / Val Loss (4 epochs) | `1.4659` / **`1.0369`** | Zero system prompt, assistant-only loss |
| Strict Format Pass (`MODE:` + `SCENE:`) | **20 / 20 (100%)** | Zero `<think>` token leakage |
| Automated Linter Pass | **18 / 20 (90%)** | Caught 1 stray prop hallucination + 1 strict safety-word hit on a calm apple+mug scene |
| White Border Leaks (`FLUX.2` 4-step) | **0 / 20 (0%)** | Full-bleed edge-to-edge candid photographs across all 20 probes |
| `FLUX.2-klein-4B` BF16 Warm Mean (L4) | **2.24 s** | Consistent with `v0.1.1` (`2.12 s`) |
| Director Warm Median (Eager PyTorch BF16) | `3.76 s` | Uncompiled HF `generate()`; GGUF `Q4_K_M` / `vLLM` serving targets `< 0.5 s` on L4 |

**Known `v1` Limits & Next Improvements**:
1. Unconditional `MODE: BW` prior (`10.9%`) collapsed to `0/20` under `top_p=0.92` decoding; runtime serving will use deterministic 12% `MODE: BW` prefix-forcing alongside a higher BW share in `v2`.
2. Mild phrasing repetition (`a single droplet clinging to...`) and high-frequency props (`tennis ball`, `lemon`) appeared across 20 probes; a `v2` diversity/DPO pass (~1.5k rows, negative pairs for phrasing tics) is planned before public launch.
3. Lightweight runtime regex linting with 1-shot retry remains enabled online to catch rare prop hallucinations.

## 2. L4 Image-Base Head-to-Head Summary (`v0.1.1`, 2026-12-05)

- **Hardware**: Google Colab NVIDIA L4 (22.0 GB usable VRAM, native BF16)
- **Resolution & Seed**: `768x768`, fixed deterministic seeds (`42..51`), borderless photographic prompt prefix
- **Probe Suite**: 10 visual-verb prompts across 4 buckets (3 Tipping Point, 3 Anomaly, 2 Mild Surreal, 2 Bright Geometric B&W Easter Eggs)

| Model (Apache-2.0) | Precision | Steps | VRAM Allocated | Warm Mean / Max Latency | White Border Leaks | Visual-Verb Hits |
| --- | --- | --- | --- | --- | --- | --- |
| **`black-forest-labs/FLUX.2-klein-4B`** | Full BF16 | 4 (`cfg=1.0`) | **14.87 GB** *(4.85 GB in 4-bit)* | **2.12 s** / 2.13 s | **0 / 10** | **7 / 10** |
| `Tongyi-MAI/Z-Image-Turbo` (6B) | 4-bit NF4 | 9 (8 DiT, `cfg=0.0`) | 13.24 GB | 7.77 s / 8.19 s | **0 / 10** *(thin black edge on 07)* | 6 / 10 |

## 3. Per-Probe Comparison (`v0.1.1`, L4 `768x768`)

| Probe | Bucket | `FLUX.2-klein-4B` (BF16, 2.12 s) | `Z-Image-Turbo` (NF4, 7.77 s) |
| --- | --- | --- | --- |
| `01_surface_tension` | Tipping Point | Miss on meniscus bulge; strong flash film tone | Miss on meniscus bulge; flatter gray lighting |
| `02_switch_middle` | Anomaly | Detached left switch (layout miss) | Clean 3-gang plate, wrong switch tilted |
| `03_orange_plug` | Mild Surreal | **Strong Pass** (rich 1990s flash shadows) | **Pass** (brighter commercial look) |
| `04_soda_tab` | Tipping Point | **Strong Pass** (crisp dark falloff & condensation) | **Pass** (clean modern counter) |
| `05_billiard_edge` | Tipping Point | **Strong Pass** (cue ball perched on leather pocket) | Partial (dropped blue chalk inside pocket) |
| `06_cooler_gap` | Anomaly | Partial (shorter center bottle instead of gap) | **Strong Pass** (clean empty slot in bottle row) |
| `07_domino_marble` | Anomaly | **Strong Pass** (fallen tiles arrested by red marble) | **Pass** (added domino dots & thin black edge) |
| `08_ice_envelope` | Mild Surreal | **Strong Pass** (crisp vignette & melting ice) | **Pass** (clean tabletop) |
| `09_bw_pool_ladder` | B&W Easter Egg | **Strong Pass** (deep silver blacks & bright ripples) | **Pass** (flatter contrast) |
| `10_bw_tennis_ball` | B&W Easter Egg | **Strong Pass** (strong geometric shadow & framing) | Partial (distant flat framing) |

## 4. Selection Decision

`black-forest-labs/FLUX.2-klein-4B` is finalized as the primary online image base:

1. **Speed fit**: `2.12 s` warm at full BF16 on L4 is **3.7x faster** than `Z-Image-Turbo` (`7.77 s`), leaving comfortable budget for the `Qwen3-4B` Visual Director (~0.4 s) inside the 4.5 to 5.8 s warm-to-develop window.
2. **Full-BF16 single-GPU co-location**: `14.87 GB` (`FLUX.2-klein-4B` BF16) + `~2.8 GB` (`Qwen3-4B` Q4) = `~17.7 GB < 22.0 GB` on one 24 GB L4, eliminating any need to quantize the image generator online.
3. **Zero border leakage verified**: Removing instant-camera brand names and negative border tokens dropped baked-in white borders from `10/10` (`exp-001`) to `0/10` (`exp-002`).
4. **Director guardrails**: Visual Director SFT/DPO will lean into Mild Surreal Wit, Macro Tipping Points, and Bright Geometric B&W while excluding micro-fluid menisci (`01`) and exact multi-switch orientations (`02`).

## 5. Historical Baseline (`v0.1.0`, Colab T4, 2026-12-05)

Initial feasibility probe on Tesla T4 (14.6 GB VRAM, 4-bit NF4): `FLUX.2-klein-4B` completed 10/10 at **4.85 GB VRAM** (44.84 s on T4 software-emulated bf16) and surfaced the baked-in border prompt bug fixed in `exp-002`; `Z-Image-Turbo` hit CUDA OOM at 10.81 GB + 2.53 GB peak before moving to L4.
