# Evaluation Report: Infinite Book of Images (`v1` to `v3`)

All offline synthesis, training, and 20-probe evaluations were executed on Google Colab (`ADR-010`) with a 100% Apache-2.0 stack (`Qwen/Qwen3-14B` teacher, `Qwen/Qwen3-4B` student, `black-forest-labs/FLUX.2-klein-4B` renderer).

## 1. Version Progression (`v1` -> `v2` -> `v3`)

| Dimension | `v1` (`exp-004`) | `v2` (`exp-008`) | `v3` Draft (`exp-011`) | `v3` Spatial Photobook (`exp-013`, Released) |
| --- | --- | --- | --- | --- |
| World / Routing Python Hacks | None (collapsed to tabletop) | 11 hardcoded `WORLDS` + mood regex + 12% B&W coin flip | Removed | **Removed (model-native `custom_pipeline`)** |
| Relevance to User Input | Weak | Random postcard lottery | Strong oblique metaphor | **Strong oblique spatial metaphor** |
| Visual Aesthetic & Scale | Tabletop still-life | Good outdoor spaces, multi-prop clutter | 62.2% tabletop/direct-flash collapse | **100% real architectural & environmental spaces** |
| Training Pipeline | SFT only | SFT only (`814` rows) | SFT + RPO-DPO (`682` rows / `310` pairs) | **2-Epoch SFT (`478` rows) + Tone-Matched 4-Way RPO-DPO (`342` pairs)** |
| Unseen 20-Probe Format Pass | 19 / 20 | 20 / 20 | 20 / 20 | **20 / 20 (100%)** |
| Unseen 20-Probe Lint Pass | 18 / 20 | 20 / 20 (2 retries) | 17 / 20 (`pill bottle` safety slip) | **20 / 20 (100%, 0 retries needed)** |
| Organic Tone Split (Zero Forcing) | N/A | Forced B&W + mood regex | `WARM 12 / WIT 8 / BW 0` | **`WARM 8 / WIT 6 / BW 6` (balanced)** |
| White Border Leaks | 0 / 20 | 0 / 20 | 0 / 20 | **0 / 20 (0%)** |

## 2. Key Engineering Findings from `exp-009` through `exp-013`

1. **Short `Avoid anchors` eliminates copy-bias (`exp-009` -> `exp-010`)**: Passing full prior scene prose into a `"do NOT reuse"` prompt primed the LLM to copy prior scenes verbatim. Passing only 1-to-2-word anchor nouns (e.g., `street awning, concrete pillar`) produced `0` rolling 4-window repeats across 20 consecutive unseen probes (`17/20` globally unique anchors).
2. **Length-normalized RPO-DPO eliminates early-EOS collapse (`exp-011`)**: Standard length-unnormalized DPO on shorter `chosen` scenes vs longer `v2` clutter `rejected` scenes caused the 4B student to emit early EOS right after `BRIDGE:` (`1/4` format pass). Switching to per-token mean log-prob (`beta=2.5`) plus an `0.25` SFT NLL anchor (`RPO-DPO`, `lr=1.5e-5`) restored **20/20** format fidelity with `99.4%` DPO reward accuracy.
3. **Tone-matched 4-way DPO restores natural `BW_AIRY` & fixes tabletop collapse (`exp-011` -> `exp-013`)**:
   - Auditing `exp-011`'s training set exposed that compressing few-shots to 3 with a tabletop marble example caused **62.2%** (`382/614`) of synthesized rows to collapse into direct-flash tabletop packshots, while unmatched DPO negatives suppressed `BW_AIRY` to `0/20`.
   - `exp-012` validated an 8-shot spatial architectural grammar (`12/12` museum-photobook frames on Colab L4).
   - `exp-013` synthesized `478` clean spatial rows (`239` unique anchors, `0/478` tabletop/direct-flash) and paired them with `342` **tone-matched** 4-way DPO pairs (`105` tabletop stock negatives, `80` `v2` clutter negatives, `80` copy-bias negatives, `54` literal/2000s bokeh negatives, and `23` explicit safety-object/gloom negatives).
   - Result on 20 unseen probes: **20/20 format pass**, **20/20 lint pass**, **0/20 tabletop packshots**, **0/20 pill/self-harm leaks**, **0/20 white border leaks**, and organic **`COLOR_WARM 8 / COLOR_WIT 6 / BW_AIRY 6`**.

## 3. Single-Backbone Bit-Exact Verification & Hardware Footprint

Verified on `black-forest-labs/FLUX.2-klein-4B` (full BF16):

- **Diffusion drift (`disable_adapter()`)**: **`0.000000` pixel MAE**, `0.0` max absolute pixel difference vs unmodified `FLUX.2-klein-4B` across fixed seeds.
- **Adapter size & VRAM**: `adapter_model.safetensors` is **63.1 MB** (BF16); mounting onto `pipe.text_encoder` adds only **+0.13 GB** over the `14.88 GB` base (`15.01 GB` mounted, ~`16.4 GB` peak during E2E inference on one 24 GB NVIDIA L4).
- **Modal GPU Snapshot Serving**: Disabling `cache_implementation="static"` avoids a ~32 s post-snapshot CUDA-graph recompile, keeping warm and first post-snapshot E2E latency around **8 to 10 s** on a single NVIDIA L4.
