# Evaluation Report: Infinite Book of Images (`v1` to `v4`)

All offline training and 60-probe evaluations were executed on Google Colab using an open-weight stack (`black-forest-labs/FLUX.2-klein-4B` Apache-2.0, `Qwen/Qwen3-4B` Apache-2.0, MIT-licensed DeepSeek teacher synthesis for `v4` / Apache-2.0 `Qwen3-14B` for `v1`-`v3`).

## 1. Frozen 60-Probe Benchmark Progression (`v3` -> `v4.0` -> `v4.1` -> `v4.2 RC` Released)

To eliminate small-sample noise from earlier 20-probe checks, `v4` introduces a frozen **60-probe benchmark** covering 9 scenario buckets: time-sensitive dining/joy (8), 3x4 consecutive same-question repeat stress tests (12), stress & low mood (8), everyday decisions (8), weather & places (6), cross-regime persona easter eggs (6), troll/gibberish/prompt injection (6), blind/emoji inputs (3), and crisis soft-landing (3).

Every release candidate passes a 5-layer funnel:
- **L1 Mechanical & Protocol Gate**: Output structure, pixel white-border detection, banned-word/safety/literal-food linting, adjacent repeat rate on consecutive draws.
- **L2 Global Diversity & Collapse Audit**: Regime distribution balance, concept frequency cap (`<= 10%`), and `google/siglip-base-patch16-384` visual cosine similarity (lower = more diverse).
- **L3 Caption-Free 4-Dim Visual Audit (1-5)**: Evaluates rendered pixels + raw user prompt only (zero internal annotations) across Physical Structure, Cultural & Emotional Comfort, Context/Time-of-Day Alignment, and Standalone Photobook Aesthetics.
- **L4 Double-Blind True vs. Shuffled Control**: Position-swapped A/B blind preference between each prompt's real generated photo and a randomly shuffled photo from the same model, verifying genuine contextual resonance rather than random wallpaper generation.
- **L5 Human Audit**: Labeled side-by-side baseline comparison plus forced exposure of the 10 lowest-scoring frames.

| Metric & Gate | Pass Threshold | `v3` (`exp-013`) | `v4.0` (`exp-020`) | `v4.1` (`exp-021`) | `v4` Released (`exp-022`, A100 BF16) |
| --- | --- | --- | --- | --- | --- |
| L1 White Border Leaks | `0 / 60` | `0 / 60` | `0 / 60` | `0 / 60` | **`0 / 60` (0%)** |
| L1 Adjacent Regime Repeats (3x4 Stress) | `0 / 9` | `9 / 9` | `0 / 9` | `0 / 9` | **`0 / 9`** |
| L2 Max Regime Deviation vs. Target | `<= 8%` | N/A (3 regimes) | `9.7%` | `15.0%` (`BW 0%`) | **`6.7%`** (`28 / 22 / 18 / 17 / 15%`) |
| L2 Global / Consecutive SigLIP Cosine | Consec `< 0.78` | `0.703 / 0.774` | `0.667 / 0.638` | `0.648 / 0.632` | **`0.638 / 0.666`** |
| L3 Blind 4-Dim Overall Mean (1-5) | `>= 4.10` | `3.767` | `4.354` | `4.717` | **`4.792`** |
| L3 Structure / Comfort / Context / Aesthetics | Each `>= 3.95` | `4.78 / 3.53 / 3.25 / 3.50` | `4.52 / 4.53 / 3.97 / 4.40` | `4.82 / 4.78 / 4.47 / 4.80` | **`4.88 / 4.88 / 4.50 / 4.90`** |
| L3 Visual Hard-Failure Rate (any dim `<= 2`) | `<= 5.0%` (`<= 3/60`) | `36.7%` (22/60) | `23.3%` (14/60) | `8.3%` (5/60) | **`5.0%` (3/60)** |
| L4 Double-Blind True vs. Shuffled Win Rate | `>= 70.0%` | `62.5%` (15/24) | `66.7%` (16/24) | `75.0%` (18/24) | **`75.0%` (18/24, 0 ties)** |

## 2. Key Engineering Findings from `v3` to `v4` (`exp-014` through `exp-022`)

1. **Photographic Realism & Projection Outperform Visual Puns (`exp-014` -> `exp-019`)**: Attempting to combine 35mm realism with surreal "dreamcore" props or language puns caused floating artifacts, eerie night clichés, and subject collisions (e.g., centering an animal on a dining prompt). Grounding `v4` in PIA intuitive fluency (100% physically real scenes) and Giora projection (emotional/time-of-day alignment without literal riddles) eliminated uncanny failures while preserving photobook allure.
2. **Context Alignment & Concept-Cap Calibration (`v4.0` -> `v4.1`)**: Early `v4.0` scored well on single-frame beauty (`4.354`) but drifted toward generic wallpapers (`wooden` appeared in 26% and `bench` in 19% of SFT rows; evening dining prompts drew daytime running tracks), limiting L4 true-vs-shuffled win rate to `66.7%`. Adding a context/time-of-day gate during synthetic curation and tightening per-concept frequency caps lifted L3 context alignment from `3.97` to `4.50` and L4 win rate to **`75.0%`**.
3. **Strict Same-Regime RPO-DPO Protects Minority Regimes (`v4.1` -> `v4.2 RC`)**: Introducing just 57 cross-regime DPO pairs in `v4.1` (`WARM_EVENING > BW_AIRY / SUNLIT_ALIVE`) collapsed `BW_AIRY` from ~10% down to `0/60`. Restoring **100% strict same-regime length-normalized RPO-DPO** (`520` pairs, `beta=2.5, sft_coef=0.25`) alongside `680` clean SFT rows immediately restored balanced 5-regime coverage (`max deviation 6.7%`, `BW_AIRY 15%`) while pushing L3 overall mean to **`4.792/5`** and hard-failure rate down to **`5.0%`**.
4. **4-Step 4B Structural Prior Filtering**: Removing high-failure props (`bouldering/climbing wall`, which triggered human-climber priors in 4-step `FLUX.2-klein-4B` despite `"no people"`, plus nested small objects and narrow slide geometry) pushed L3 Physical Structure to **`4.88/5`** with **0/60** human-face leaks.

## 3. Single-Backbone Bit-Exact Verification & Production L4 Footprint

Verified on a single 24 GB NVIDIA L4 (`black-forest-labs/FLUX.2-klein-4B` full BF16):

- **Adapter size & VRAM**: `director_lora/adapter_model.safetensors` is **63.1 MB** (BF16, `r=16, alpha=32`); mounting onto `pipe.text_encoder` adds **+0.13 GB** over the `14.88 GB` base (`~15.2 GB` mounted with dual adapters, `~16.6 GB` peak VRAM during E2E inference).
- **Zero diffusion drift**: `0.000000` pixel MAE and `0` bitwise element diffs across all 252 LoRA target layers after merged-Turn-1 + double-buffered CPU base-weight restore cycles (`disable_adapter()`).
- **Production L4 warm latency**: ~65 ms single-forward base-weight implicit crisis gate, ~3.5 to 4.7 s merged Director v4 Turn 1 + ~0.65 s exact CPU restore + ~2.35 s 4-step FLUX.2 diffusion + Darkroom v4 (`~7.5 to 8.5 s` warm E2E on L4; `< 1.0 s` inline text-adapter redirect).
