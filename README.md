# Infinite Book of Images (无限答案之图)

[Live Playground](https://shuoh.me/) · [Design Spec](./SPEC.md) · [Eval Report](./EVAL_REPORT.md) · [Changelog](./CHANGELOG.md)

> **Status**: Active R&D (`v0.1.1` L4 head-to-head completed; `FLUX.2-klein-4B` locked as primary runtime base)

An instant-film visual oracle built on pure Apache-2.0 open weights, designed as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers).

Instead of returning a sentence, **Infinite Book of Images** answers any question (or an empty shutter press) with a single 1:1 direct-flash instant photograph. No prose, no explanations, no advice.

## Core Design Principles

- **Pure visual oracle, zero text clutter**: The developing photograph is the entire response, removing bilingual phrasing friction and letting the 4 to 5 second inference window serve as authentic darkroom development time.
- **Clean, unsentimental instant-film aesthetic**: ~90% crisp 1990s on-camera direct-flash color on modern everyday surfaces (stainless steel, ceramic tiles, terrazzo, glass, clean color accents) plus ~10% bright geometric monochrome easter eggs. Strictly zero human faces, zero hands, zero text/logos, and zero gloomy decay props.
- **Visual verbs over static still lifes**: Ordinary still lifes look pleasant but fail to spark association. The Visual Director constrains outputs to three tension-carrying structures: Mild Surreal Wit, Macro Tipping Points, and Simple Anomalies.
- **Single-GPU co-located architecture (pure Apache-2.0)**:
  - **Stage 1 (Visual Director)**: `Qwen/Qwen3-4B` fine-tuned via SFT + DPO to translate any question into a crisp visual-verb photography prompt (~2.8 GB Q4, < 0.5 s warm).
  - **Stage 2 (Darkroom Generator)**: `black-forest-labs/FLUX.2-klein-4B` (4-step distilled, Apache-2.0; verified at **2.12 s warm** and **14.87 GB full BF16** on NVIDIA L4, or **4.85 GB** in 4-bit NF4) paired with a dual-trigger darkroom style LoRA. Both stages fit on a single 24 GB L4 GPU (~17.7 GB combined).
- **Clean Apache-2.0 data lineage**: All training images and director datasets are produced exclusively from permissive Apache-2.0 open weights (or creator-owned / CC0 originals), with zero closed-model distillation.

## Current Baseline (`v0.1.1`, NVIDIA L4 `768x768`)

See [EVAL_REPORT.md](./EVAL_REPORT.md) for the full 10-probe L4 head-to-head between `FLUX.2-klein-4B` and `Z-Image-Turbo`:

| Model (Apache-2.0) | Precision / Steps | Warm Mean (L4) | VRAM | White Border Leaks | Visual-Verb Hits |
| --- | --- | --- | --- | --- | --- |
| **`black-forest-labs/FLUX.2-klein-4B`** *(selected)* | Full BF16 / 4 steps | **2.12 s** | 14.87 GB *(4.85 GB 4-bit)* | **0 / 10** | **7 / 10** |
| `Tongyi-MAI/Z-Image-Turbo` (6B) | 4-bit NF4 / 8 DiT steps | 7.77 s | 13.24 GB | 0 / 10 | 6 / 10 |

## Repository Layout

```text
.
├── README.md        # Overview, architecture & current v0.1 baseline
├── SPEC.md          # Visual aesthetic, visual-verb taxonomy, architecture & safety spec
├── EVAL_REPORT.md   # Open-weight baseline evaluation and capability boundaries
├── CHANGELOG.md     # Public milestone log
├── AGENTS.md        # Public repo contribution & minimal-surface guardrails
├── LICENSE          # Apache-2.0
├── NOTICE           # Trademark & attribution notice
└── SECURITY.md      # Vulnerability & safety reporting policy
```

## License & Contact

- **License**: Apache-2.0
- **Security & Safety**: See [SECURITY.md](./SECURITY.md)
- **Maintained by**: Project Tharsis (`hi@shuoh.me`)
