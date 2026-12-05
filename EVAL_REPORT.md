# Evaluation Report (`v2` Unified Single-Backbone & Open-Weight Benchmarks)

This report documents all Apache-2.0 evaluations across image-base selection (`v0.1.1`), Visual Director `v1` (`v0.2.0`), single-backbone unification verification (`exp-007`), `v2` multi-world + 3-tone training (`exp-008`), and live single-L4 Modal serving.

## 1. Visual Director `v2` Unified Single-Backbone Evaluation (`exp-008`, 2026-12-05)

- **Unified Stack (100% Apache-2.0)**: `black-forest-labs/FLUX.2-klein-4B` (full BF16) + `director-qwen3-4b-v2` LoRA (`r=16, alpha=32`, **63.1 MB** BF16) mounted directly onto `pipe.text_encoder`, followed by Darkroom v3 grading (`768x768`, 4 diffusion steps, `cfg=1.0`).
- **Dataset (`director_v2`)**: `814` clean rows (`732` train / `82` val) synthesized strictly with `Qwen/Qwen3-14B` (`enable_thinking=False`) across 13 prompt buckets, 11 contemporary worlds (`still_life_wit` capped at `12.6%`), and 3 tones (`480 COLOR_WIT`, `243 COLOR_WARM`, `91 BW_AIRY`).
- **Held-Out Suite**: 20 unseen prompts spanning ZH/EN career, relationship, and daily choices, ZH/EN low-mood vents, place names (`镰仓`, `Reykjavik`), emoji (`🎲☕️`), empty shutter, SQL injection trap, weather lookup trap, high-risk crisis prompt, and benign hyperbole (`literally dying for a cold beer`).

### `v1` vs `v2` Progression

| Metric | `v1` (`v0.2.0`, Dual-Model) | `v2` (`exp-008`, Single-Backbone) |
| --- | --- | --- |
| Training Rows (Apache-2.0 `Qwen3-14B`) | `570` (`513` train / `57` val) | **`814`** (`732` train / `82` val) |
| SFT Validation Loss | `1.0369` (4 epochs) | **`0.6317`** (3 epochs, `266.6 s` on A100) |
| Adapter Artifact Size | Full FP32/BF16 LoRA | **`63.1 MB`** compact BF16 safetensors |
| Serving Architecture | Separate LLM + FLUX.2 (`~17.7 GB`) | **Single backbone** (`15.01 GB` mounted / `16.35 GB` peak) |
| Strict Format Pass (20 unseen) | `20 / 20` (100%) | **`20 / 20` (100%)** |
| Automated Linter Pass (20 unseen) | `18 / 20` (90%) | **`20 / 20` (100%)** (`2` runtime retries: `H09`, `H19`) |
| White Border Leaks (`FLUX.2` 4-step) | `0 / 20` (0%) | **`0 / 20` (0%)** |
| Mood & Crisis `COLOR_WARM` Routing | Not supported (all color used cold flash) | **`5 / 5` (100%)** |
| Evaluated Tone Split (20 unseen) | `20 COLOR` / `0 BW` (prior collapsed) | **`10 COLOR_WIT` / `6 COLOR_WARM` / `4 BW_AIRY`** |
| Visual Variety | Tabletop close-up collapse + recurring droplets/lemons | 11 distinct architectural, outdoor, twilight & still-life spaces |

## 2. Single-Backbone Unification & Drift Verification (`exp-007`, 2026-12-05)

Before training `v2`, `exp-007` verified four hard engineering gates for mounting a `Qwen/Qwen3-4B` LoRA directly inside `FLUX.2-klein-4B`'s `text_encoder` (`Qwen3ForCausalLM`, 36 layers, `hidden_size=2560`, `vocab_size=151936`):

| Gate | Measured Result | Verdict |
| --- | --- | --- |
| LoRA Generation on `pipe.text_encoder` | `5 / 5` strict format pass | **PASS** |
| Diffusion Drift (`disable_adapter()`) | Pixel MAE = **`0.000000`**, max pixel diff = **`0.0`** | **BIT-EXACT PASS** |
| Adapter VRAM Overhead | `14.87 GB` base -> **`15.00 GB`** mounted (`+0.13 GB`), **`16.35 GB`** E2E peak | **PASS (< 24 GB L4)** |
| Adapter Toggle Overhead | `37.3 ms` | **PASS** |

### Live Single-L4 Serving Latency & Snapshot Finding (Modal, 2026-12-05)

| Runtime Mode (Single NVIDIA L4, BF16) | First Post-Snapshot Request | Warm Request E2E | Peak VRAM | Notes |
| --- | --- | --- | --- | --- |
| `cache_implementation="static"` (`torch.compile`) | `40.3 s` *(+ snapshot restore > 45 s)* | `8.65 s` | `16.35 GB` | Empty CUDA Graph warning on `PeftModel` + ~32 s post-snapshot recompile |
| **Eager Dynamic KV Cache (`use_static_cache=False`, production)** | **`9.21 s`** | **`8.3 to 10.2 s`** (`2.09 s` FLUX.2) | **`16.35 GB`** | Eliminates post-snapshot recompile stall; `143 to 169 KB` JPEG output |

> Note: On Colab A100-SXM4 (`~1.5 TB/s` memory bandwidth), compiled static KV cache reached `865.5 ms` (`65.8 tok/s`) for the Director and `0.73 s` for `FLUX.2-klein-4B`. On a single NVIDIA L4 (`~300 GB/s` memory bandwidth) with serverless GPU Memory Snapshots, eager dynamic KV cache avoids the ~32 s post-snapshot recompilation penalty and keeps cold recovery safely inside edge timeouts.

## 3. Open-Weight Image-Base Head-to-Head (`v0.1.1`, L4 `768x768`)

Evaluated on Google Colab NVIDIA L4 (22.0 GB usable VRAM, native BF16) across 10 fixed-seed visual-verb probes (Tipping Point, Anomaly, Mild Surreal, Bright Geometric B&W):

| Model (Apache-2.0) | Precision | Steps | VRAM Allocated | Warm Mean / Max Latency | White Border Leaks | Visual-Verb Hits |
| --- | --- | --- | --- | --- | --- | --- |
| **`black-forest-labs/FLUX.2-klein-4B`** | Full BF16 | 4 (`cfg=1.0`) | **14.87 GB** *(4.85 GB in 4-bit)* | **2.12 s** / 2.13 s | **0 / 10** | **7 / 10** |
| `Tongyi-MAI/Z-Image-Turbo` (6B) | 4-bit NF4 | 9 (8 DiT, `cfg=0.0`) | 13.24 GB | 7.77 s / 8.19 s | **0 / 10** *(thin black edge on 07)* | 6 / 10 |

`FLUX.2-klein-4B` won on speed (**3.7x faster** at full BF16), zero border leakage once instant-camera brand tokens were removed, and native `Qwen3-4B` encoder compatibility enabling single-backbone unification.

## 4. Known `v2` Limits & Planned Polish

1. **Multi-motif blending within the same world**: When two prompts land on the same `world_key` (e.g., `coast_breeze` or `sports_sky`), the `v2` student tends to combine multiple motifs from that world's descriptor. A future `v2.1` split into 30+ single-motif sub-worlds will increase visual sparsity; at runtime, the rolling `maxlen=4` deque prevents consecutive world repeats.
2. **L4 memory-bandwidth ceiling (~8.5 s warm E2E)**: Running full BF16 `Qwen3-4B` Director tokens on an L4 accounts for ~6 s of the ~8.5 s warm E2E time. Optional future 8-bit/FP8 quantization of the Director weights (keeping diffusion in BF16) can cut L4 warm latency roughly in half without changing the single-backbone architecture.
