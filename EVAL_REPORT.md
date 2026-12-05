# Evaluation Report (`v0.1` Open-Weight Baseline Probe)

This report documents the initial open-weight image-base feasibility audit (`exp-001-base-probe`, 2026-12-05) before LoRA training or Visual Director fine-tuning.

## 1. Test Setup

- **Hardware**: Google Colab Tesla T4 (14.6 GB VRAM, Turing architecture; bfloat16 emulated)
- **Resolution & Seed**: `768x768`, fixed deterministic seeds (`42..51`)
- **Probe Suite**: 10 visual-verb prompts across 4 buckets (3 Tipping Point, 3 Anomaly, 2 Mild Surreal, 2 Bright Geometric B&W Easter Eggs)
- **Quantization**: 4-bit NF4 (`bitsandbytes`) on both `transformer` and `text_encoder`

## 2. Models Tested

| Model (Apache-2.0) | Steps | Guidance | VRAM Allocated | Status | Warm Mean Latency (T4) |
| --- | --- | --- | --- | --- | --- |
| `black-forest-labs/FLUX.2-klein-4B` | 4 | 1.0 | **4.85 GB** | Completed (10/10) | 44.84 s *(T4 software bf16; expected 2 to 4 s on native bf16 L4/A10G)* |
| `Tongyi-MAI/Z-Image-Turbo` (6B) | 9 (8 DiT) | 0.0 | 10.81 GB + 2.53 GB peak | CUDA OOM on 14.6 GB T4 | Pending offload / L4 re-run (`exp-002`) |

## 3. Capability Audit (`FLUX.2-klein-4B`, 4-step NF4, zero LoRA)

| Probe | Bucket | Result | Observation |
| --- | --- | --- | --- |
| `01_surface_tension` | Tipping Point | Miss (micro-physics) | Clean glass of full water with strong flash look, but missed the domed surface-tension bulge above the rim. |
| `02_switch_middle` | Anomaly | Partial / Miss | Rendered clean 3-gang white switch plate, but inverted position and failed to balance the 3rd rocker mid-way. |
| `03_orange_plug` | Mild Surreal | **Strong Pass** | Crisp white power plug firmly inserted into a fresh orange on glossy white tiles; natural flash falloff and film tone. |
| `04_soda_tab` | Tipping Point | **Strong Pass** | Unbranded condensation-beaded metallic red can with half-open tab on brushed stainless steel; high realism. |
| `05_billiard_edge` | Tipping Point | Partial | Accurate green felt, cue ball, and blue chalk, but omitted the corner pocket that carries the tension. |
| `06_cooler_gap` | Anomaly | Partial | Rendered shorter bottle in the middle instead of an empty gap. |
| `07_domino_marble` | Anomaly | Miss (mechanics) | Placed dominos flat in a line around the red marble rather than arrested mid-fall. |
| `08_ice_envelope` | Mild Surreal | **Strong Pass** | Clean melting ice cube with damp watermark on an open blank white envelope; crisp deadpan tone. |
| `09_bw_pool_ladder` | B&W Easter Egg | **Strong Pass** | Bright sunlit geometric ripples and stainless steel ladder with authentic silver-gelatin grain. |
| `10_bw_tennis_ball` | B&W Easter Egg | **Strong Pass** | Sharp court line and net shadow; darkroom monochrome pass cleanly removes faint residual tint on the ball. |

## 4. Key Takeaways Feeding Into `exp-002` and Training

1. **4.85 GB footprint validates single-GPU co-location**: `FLUX.2-klein-4B` leaves wide VRAM headroom next to a 4-bit `Qwen3-4B` Visual Director (~2.8 GB) on one 24 GB GPU.
2. **Bias the Visual Director to 4B strengths**: Mild Surreal Wit and clear Macro State / Geometric B&W hit 5/5 even at 4 steps without LoRA. Avoid micro-fluid physics and multi-object ordinal mechanics in director training data.
3. **Fix baked-in frame leakage**: Including instant-camera brand names or negative border phrasing triggered white borders across 10/10 outputs. Next probe (`exp-002`) removes all frame/border tokens and verifies full-bleed edge-to-edge generation plus `Z-Image-Turbo` comparison.
