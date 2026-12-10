# Evaluation Report (`v0.5.1` Pure Open-Source Ceiling Study)

> All training and calibration data strictly excludes closed commercial model outputs. Commercial frontier baselines appear below strictly as read-only offline evaluation references on frozen unseen test sets.

## 1. Phase 0: Apache-2.0 Image Base Shootout (12 Diagnostic Prompts)

Four permissive Apache-2.0 image bases were evaluated head-to-head on 12 unseen physical scenes (including bright planar geometry, backlit interior thresholds, misty daylight, monochrome shadow geometry, and low-light dusk):

| Base Model (Apache-2.0) | Params | Peak VRAM (BF16) | Warm Latency (96 GB Blackwell) | Visual Findings |
| --- | --- | --- | --- | --- |
| `FLUX.2-klein-4B` | 4B | 16.28 GB | 2.16 s (L4) | Digital micro-sharpening, stiff framing, blown-out night flash; **eliminated** |
| `Z-Image-Turbo` (borderless, 768px) | 6B | 20.65 GB | 1.21 s | **Winner**: most natural analog balance and composition out-of-the-box; fits single GPU |
| `Z-Image` Base (1024px) | 6B | 21.70 GB | 17.18 s | Best undistilled training base for LoRA, then transferred cleanly onto `Z-Image-Turbo` |
| `Qwen-Image-2512` (1024px) | 20B | 57.97 GB | 20.50 s | Strongest long-prompt detail fidelity, but high-contrast commercial digital look and 58 GB VRAM |

## 2. Track A: `Qwen3-14B` Multi-Stage Director Ablation

Using a compact ~350-token system prompt (12x shorter than a frontier-model rulebook) on the frozen benchmark suite (`eval_60` + 10 unseen bilingual implicit crisis prompts + 8 multi-turn owner/dinner chains + 14 unseen endorsement/contrast tests + 4 empty-profile leakage checks):

| Stage | `eval_60` Pass | Cliches | Implicit Crisis (10) | Dinner 3-Reshoot | Zero-Shot Endorsement (14) | `owner_profile=none` Isolation (4) |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-14B` Zero-Shot Base | 13/60 | 16 | 8/10 | 2/3 | N/A | N/A |
| Stage 1: Pure-MIT SFT (`1,586` rows) | 55/60 | 0 | 10/10 | 3/3 | N/A | N/A |
| Stage 2: Same-Regime DPO (`806` pairs) | 59/60 | 0 | 8/10 | 2/3 | N/A | N/A |
| Stage 3: Deterministic Verifier GRPO (`180` prompts) | 58/60 | 0 | 10/10 | 3/3 | N/A | N/A |
| **Stage 4 (`v0.5.1` Generic Calibration, zero personal data)** | **59/60** | **0** | **10/10** | **3/3** | **13/14** (`14/14` w/ `repeat<=2` guard) | **4/4 (0 leakage)** |

- **Zero-shot generalization proof**: Stage 4 trained strictly on 4 fictional personas plus `owner_profile: none` (hard-asserted zero personal site-owner strings in training data) and still achieved `59/60` on `eval_60`, `10/10` unseen implicit crisis, `13/14` zero-shot endorsement/contrast accuracy, and `4/4` zero leakage when `owner_profile: none`.
- **Balanced 5-regime distribution on `eval_60`**: `SUNLIT_ALIVE=23`, `QUIET_WONDER=15`, `WARM_EVENING=10`, `PLAYFUL_GLANCE=5`, `BW_AIRY=3` (`NATURAL=55`, nocturnal flash=`1`).

## 3. 2x2 Cold-Eye Blind Attribution Study (`n = 16` Stratified Prompts)

To separate director quality from image-generator quality, 16 stratified prompts from `eval_60` were rendered across all four combinations (`64` images total), shuffled into anonymized A/B/C/D grids with zero model names and zero scene annotations, scored purely on `visitor_input + photograph`, and unblinded afterward:

| Arm | Director | Image Renderer | Blind Avg (/10) | Rel. to Ref | Avg Rank (1-4) | vs Ref (W/T/L) | Win+Tie vs Ref |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Ref (Commercial)** | Frontier Commercial LLM | Commercial Image API (low) | **9.09** | 100.0% | 1.44 | Baseline | 50.0% |
| **Ablation-1 (Director Only)** | **`Qwen3-14B` Open GRPO** | Commercial Image API (low) | **8.98** | **98.8%** | **1.66** | **3 / 6 / 7** | **56.2%** |
| **Ablation-2 (Image Only)** | Frontier Commercial LLM | `Z-Image-Turbo` + Base LoRA (0.7) | 8.04 | 88.4% | 3.53 | 0 / 0 / 16 | 0.0% |
| **Full-Open (`v0.5.0` before trim)** | **`Qwen3-14B` Open GRPO** | `Z-Image-Turbo` + Base LoRA (0.7) | **7.97** | **87.6%** | **3.38** | 0 / 1 / 15 | 6.2% |

### Attribution Conclusions
1. **Director parity achieved (`98.8%`)**: On the exact same renderer, the pure open-source `Qwen3-14B` director tied or beat the frontier commercial model on **56.2%** of stratified prompts (`8.98` vs `9.09`), and slightly outranked it when paired with `Z-Image` (`3.38` vs `3.53`).
2. **Image layer owns ~90% of the residual gap**: The `v0.5.0` visual probe reached `~88%` absolute quality but suffered 2/16 white borders and 7/16 thin dark scan rims.

## 4. `v0.5.1` Visual Polish Verification (Post-Blind Fix)

Addressing the exact failure modes surfaced by the 2x2 audit:
- Removed 12 dark-void flash shots and 2 derelict buildings from the 75-image pool (leaving 61 habitable images).
- Applied uniform 5% inset cropping and a warm 1979 cream-haze curve before retraining `zimage_v51_lora` (`r=32`, 350 steps on `Z-Image` Base, mounted onto `Z-Image-Turbo` at `0.75`).
- Paired with a 2ms border-trim safety guard at inference time.
- **Verified 16-prompt outcome**: **0/16** white border leaks, **0/16** dark scan-edge artifacts, and visibly warmer, softer analog highlight rolloff across daylight and dusk scenes.
