# Infinite Book of Images (无限答案之图)

[Live Playground](https://shuoh.me/) · [Design Spec](./SPEC.md) · [Eval Report](./EVAL_REPORT.md) · [Changelog](./CHANGELOG.md)

> **Status**: Active R&D (`v0.2.0` Visual Director v1 trained on pure Apache-2.0 data & verified end-to-end with `FLUX.2-klein-4B` on L4)

An instant-film visual oracle built on pure Apache-2.0 open weights, designed as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers).

Instead of returning a sentence, **Infinite Book of Images** answers any question (or an empty shutter press) with a single 1:1 direct-flash instant photograph. No prose, no explanations, no advice.

## Core Design Principles

- **Pure visual oracle, zero text clutter**: The developing photograph is the entire response, removing bilingual phrasing friction and letting the 4 to 5 second inference window serve as authentic darkroom development time.
- **Clean, unsentimental instant-film aesthetic**: ~88% crisp modern direct-flash color across outdoor urban public spaces (running tracks, courts, rooftops, seaside steps, sidewalk cafes, convenience stores, subway platforms) and clean indoor surfaces, plus ~12% bright geometric monochrome easter eggs. Strictly contemporary real-world objects under real gravity, zero human faces, zero hands, zero text/logos, and zero gloomy decay props.
- **Visual verbs over static still lifes**: Ordinary still lifes look pleasant but fail to spark association. The Visual Director constrains outputs to three tension-carrying structures: Mild Surreal Wit, Macro Tipping Points, and Simple Anomalies.
- **Single-GPU co-located architecture (pure Apache-2.0)**:
  - **Stage 1 (Visual Director)**: `Qwen/Qwen3-4B` fine-tuned via SFT + DPO to translate any question into a crisp visual-verb photography prompt (~2.8 GB Q4, < 0.5 s warm).
  - **Stage 2 (Darkroom Generator)**: `black-forest-labs/FLUX.2-klein-4B` (4-step distilled, Apache-2.0; verified at **2.12 s warm** and **14.87 GB full BF16** on NVIDIA L4, or **4.85 GB** in 4-bit NF4) paired with a dual-trigger darkroom style LoRA. Both stages fit on a single 24 GB L4 GPU (~17.7 GB combined).
- **Clean Apache-2.0 data lineage**: All training images and director datasets are produced exclusively from permissive Apache-2.0 open weights (or creator-owned / CC0 originals), with zero closed-model distillation.

## Current Milestones (`v0.2.0`, NVIDIA L4 `768x768`)

See [EVAL_REPORT.md](./EVAL_REPORT.md) for both the L4 image-base head-to-head and the `v0.2.0` end-to-end Visual Director v1 evaluation:

| Stage / Model (Apache-2.0) | Setup | Verified Result (L4) |
| --- | --- | --- |
| **Visual Director v1** (`Qwen/Qwen3-4B` LoRA SFT) | Zero system prompt, `570` grounded outdoor/indoor rows (`68.1%` outdoor) | `eval_loss = 1.0369`, **20/20** format pass, **18/20** lint pass, **0/20** border leaks |
| **Darkroom Base** (`black-forest-labs/FLUX.2-klein-4B`) | Full BF16 / 4 steps (`cfg=1.0`, `768x768`) | **2.12 to 2.24 s** warm mean, **14.87 GB** VRAM, **0/20** border leaks |
| Baseline runner-up (`Tongyi-MAI/Z-Image-Turbo` 6B) | 4-bit NF4 / 8 DiT steps | `7.77 s` warm mean, `13.24 GB` VRAM, `6/10` visual-hook hits |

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
