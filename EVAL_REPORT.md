# Evaluation Report (`v0.1.1` Open-Weight L4 Head-to-Head)

This report tracks pre-LoRA open-weight image-base evaluations (`exp-001` on T4 and `exp-002` on NVIDIA L4) using pure Apache-2.0 models before style LoRA or Visual Director fine-tuning.

## 1. L4 Head-to-Head Summary (`exp-002`, 2026-12-05)

- **Hardware**: Google Colab NVIDIA L4 (22.0 GB usable VRAM, native BF16)
- **Resolution & Seed**: `768x768`, fixed deterministic seeds (`42..51`), borderless photographic prompt prefix
- **Probe Suite**: 10 visual-verb prompts across 4 buckets (3 Tipping Point, 3 Anomaly, 2 Mild Surreal, 2 Bright Geometric B&W Easter Eggs)

| Model (Apache-2.0) | Precision | Steps | VRAM Allocated | Warm Mean / Max Latency | White Border Leaks | Visual-Verb Hits |
| --- | --- | --- | --- | --- | --- | --- |
| **`black-forest-labs/FLUX.2-klein-4B`** | Full BF16 | 4 (`cfg=1.0`) | **14.87 GB** *(4.85 GB in 4-bit)* | **2.12 s** / 2.13 s | **0 / 10** | **7 / 10** |
| `Tongyi-MAI/Z-Image-Turbo` (6B) | 4-bit NF4 | 9 (8 DiT, `cfg=0.0`) | 13.24 GB | 7.77 s / 8.19 s | **0 / 10** *(thin black edge on 07)* | 6 / 10 |

## 2. Per-Probe Comparison (`exp-002`, L4 `768x768`)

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

## 3. Selection Decision

`black-forest-labs/FLUX.2-klein-4B` is finalized as the primary online image base:

1. **Speed fit**: `2.12 s` warm at full BF16 on L4 is **3.7x faster** than `Z-Image-Turbo` (`7.77 s`), leaving comfortable budget for the `Qwen3-4B` Visual Director (~0.4 s) inside the 4.5 to 5.8 s warm-to-develop window.
2. **Full-BF16 single-GPU co-location**: `14.87 GB` (`FLUX.2-klein-4B` BF16) + `~2.8 GB` (`Qwen3-4B` Q4) = `~17.7 GB < 22.0 GB` on one 24 GB L4, eliminating any need to quantize the image generator online.
3. **Zero border leakage verified**: Removing instant-camera brand names and negative border tokens dropped baked-in white borders from `10/10` (`exp-001`) to `0/10` (`exp-002`).
4. **Director guardrails**: Visual Director SFT/DPO will lean into Mild Surreal Wit, Macro Tipping Points, and Bright Geometric B&W while excluding micro-fluid menisci (`01`) and exact multi-switch orientations (`02`).

## 4. Historical Baseline (`exp-001`, Colab T4, 2026-12-05)

Initial feasibility probe on Tesla T4 (14.6 GB VRAM, 4-bit NF4): `FLUX.2-klein-4B` completed 10/10 at **4.85 GB VRAM** (44.84 s on T4 software-emulated bf16) and surfaced the baked-in border prompt bug fixed in `exp-002`; `Z-Image-Turbo` hit CUDA OOM at 10.81 GB + 2.53 GB peak before moving to L4.
