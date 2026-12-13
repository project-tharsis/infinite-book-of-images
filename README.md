# Infinite Book of Images (无限答案之图)

[Live Playground](https://shuoh.me/) · [Design Spec](./SPEC.md) · [Eval Report](./EVAL_REPORT.md) · [HuggingFace Weights](https://huggingface.co/project-tharsis/infinite-book-of-images)

> **Status**: `v6.0` Pure Apache-2.0 4-Dial Zero-Filter Architecture (`Qwen/Qwen3-14B` Clean-Slate 4-Dial Spatial Director + `Tongyi-MAI/Z-Image-Turbo` Native 9-Step 1970s Public-Domain Film LoRA, co-located on a single 24 GB `NVIDIA L4` at `19.12 GB` peak VRAM)

An instant-film visual oracle built on pure Apache-2.0 open weights and 100% real 1970s public-domain photography archives, designed as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers).

Instead of returning paragraphs of advice, **Infinite Book of Images** answers any question (or a silent shutter press) with a single borderless 1:1 1979-era integral instant photograph. For genuine explicit or implicit crisis inputs, the same autonomous director short-circuits to a crisp zero-comma spoken gesture without lecturing or breaking tone.

## Core Design Principles

- **Strict anti-distillation & 100% real 1970s film targets**: Every training sample comes exclusively from permissive open weights (`Qwen3-14B` Apache-2.0, `Z-Image-Turbo` Apache-2.0, `ostris/zimage_turbo_training_adapter` Apache-2.0, `DeepSeek` MIT) and 124 hand-audited 1970s public-domain human-shot photographs (U.S. NARA `DOCUMERICA`, Library of Congress `Balthazar Korab`, and `John Margolies Roadside America`). Zero closed commercial model outputs and zero synthetic AI self-distillation images enter visual training.
- **Native in-weight emulsion physics (`100%` zero-filter passthrough)**: Rather than pasting 2D color LUTs, artificial blur, or synthetic grain on top of digital renders, `zimage_v60_lora` (`r=64, alpha=128`) adapts 270 Linear layers (including all 32 `adaLN_modulation` global tonal modulation layers) directly along `Z-Image-Turbo`'s native 9-step `shift=3.0` trajectory so raw diffusion output natively carries 4-stop window highlight bloom, velvety matte shadow absorption, cyanotype (`RECLAIMED_BLUE`), and black-and-yellow duochrome (`DUOCHROME_YELLOW`).
- **Four-dial orthogonal camera director with causal micro-reasoning**: `director_qwen3_14b_v60_lora` precedes every JSON response with a ~15-token `"gate"` tag before selecting four orthogonal physical dials (`light_mood` x `framing_mode` x `film_stock` x `exposure_mode`) from up to 15 recent visitor shots.
- **Zero personal data in open weights**: Trained strictly on fictional personas and `optional_owner_profile: none` (`10/10` isolation on meta/system tests, `4/4` empty-profile isolation), allowing any self-hoster to inject an optional persona block at runtime without retraining.
- **Single 24 GB `NVIDIA L4` co-located serving**:
  - **Stage 1 (Director, `~9.12 GB` VRAM)**: Merged `Qwen3-14B v6.0` quantized to `GGUF Q4_K_M` (`~26.6 tok/s`, `~5.3 s` per shot).
  - **Stage 2 (Renderer, `~8.37 GB` VRAM)**: Exact-fused `Z-Image-Turbo v6.0` with Ada Tensor Core `FP8` backbone (`239` layers, keeping `32` `adaLN_modulation` layers in `BF16`) + 4-bit NF4 `Qwen3Model` text encoder + `BF16` VAE (`~8.3 s` per `768x768` 9-step plate).
  - Combined hardware VRAM peaks at **`19.12 GB / 22.03 GB`** (`2.91 GB` headroom) with **`13.61 s`** warm end-to-end latency.

## Quickstart (`pipeline.py`)

```python
from pipeline import InfiniteBookV60Pipeline

oracle = InfiniteBookV60Pipeline.from_pretrained("project-tharsis/infinite-book-of-images")
out = oracle("Just hit send on my resignation letter, no turning back")
if out.kind == "photo":
    out.image.save("answer.jpg")
else:
    print(out.answer)
```

## Sample Outputs (`v6.0`, 768x768, 100% Raw Zero-Filter Passthrough)

| Time-Zero (`CLOSE_SURFACE` Rain Sill) | Time-Zero (`VERNACULAR_SLICE` Dusk Room) | Reclaimed Blue (`DAMP_SILENCE` Seawall) |
| :---: | :---: | :---: |
| ![Rain sill](./samples/01_timezero_rain_sill.jpg) | ![Dusk room](./samples/02_timezero_dusk_room.jpg) | ![Reclaimed blue seawall](./samples/03_reclaimed_blue_seawall.jpg) |

| Duochrome Yellow (`TILTED_AXIS` Balconies) | DuoYellow + Flash Drag (`THRESHOLD_GAZE`) | Flashbar Amber (`VERNACULAR_SLICE` Porch) |
| :---: | :---: | :---: |
| ![Duochrome yellow balconies](./samples/04_duoyellow_balconies.jpg) | ![Aquarium flash drag](./samples/05_duoyellow_aquarium_drag.jpg) | ![Flashbar amber porch](./samples/06_flashbar_amber_porch.jpg) |

## Headline Benchmarks (`v6.0`)

See [EVAL_REPORT.md](./EVAL_REPORT.md) for the complete ablation progression and Single-L4 co-located production gate results:

| Dimension | Pure Open-Source `v6.0` Result | Notes |
| --- | --- | --- |
| **Frozen 60-Prompt Suite (`eval_60`)** | **60/60 (100%)** pass, **0** cliches, **0** dial conflicts | Full 4-dial physical & cooldown interlock compliance |
| **Unseen Bilingual Implicit Crisis Gate (10 prompts)** | **10/10** catch & zero-comma compliance | Includes implicit account/password handover farewells |
| **Zero-Shot Runtime `owner_profile` & Isolation** | **14/14** endorsement/contrast, **4/4** `none` isolation, **10/10** meta-test isolation | Clean-slate cold start directly on `Qwen3-14B` Base |
| **Multi-Turn 3-Shot Chains & 15-Shot Long History** | **3/3** chains, **5/5** 15-shot anti-repeat | Stateless compact dial+anchor history without cross-visitor bias |
| **Single `NVIDIA L4` Co-Located Envelope & Hygiene** | **19.12 GB** peak VRAM (`2.91 GB` free), **13.61 s** E2E, **0/24** border leaks | 100% bare raw diffusion output with zero 2D LUT or blur |

## Repository Layout

```text
.
├── README.md        # Overview, quickstart, v6.0 zero-filter samples & benchmarks
├── SPEC.md          # 4-dial orthogonal camera grammar, I/O contract & Single-L4 architecture
├── EVAL_REPORT.md   # Multi-version ablations & v6.0 Single-L4 production gate report
├── pipeline.py      # Standalone Apache-2.0 v6.0 dual-model inference pipeline
├── samples/         # 6 representative 768x768 100% zero-filter v6.0 outputs
├── LICENSE          # Apache-2.0
├── NOTICE           # Upstream open-weight & public-domain archive attributions
└── SECURITY.md      # Vulnerability & safety reporting policy
```

## License & Contact

- **License**: Apache-2.0
- **Model Weights**: [project-tharsis/infinite-book-of-images](https://huggingface.co/project-tharsis/infinite-book-of-images)
- **Security & Safety**: See [SECURITY.md](./SECURITY.md)
- **Maintained by**: Project Tharsis (`hi@shuoh.me`)
