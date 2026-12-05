# Infinite Book of Images (无限答案之图)

[Live Playground](https://shuoh.me/) · [Design Spec](./SPEC.md) · [Eval Report](./EVAL_REPORT.md) · [Changelog](./CHANGELOG.md)

> **Status**: Active R&D (`v0.1` open-weight baseline verified; LoRA & Visual Director training in progress)

An instant-film visual oracle built on pure Apache-2.0 open weights, designed as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers).

Instead of returning a sentence, **Infinite Book of Images** answers any question (or an empty shutter press) with a single 1:1 direct-flash instant photograph. No prose, no explanations, no advice.

## Core Design Principles

- **Pure visual oracle, zero text clutter**: The developing photograph is the entire response, removing bilingual phrasing friction and letting the 4 to 5 second inference window serve as authentic darkroom development time.
- **Clean, unsentimental instant-film aesthetic**: ~90% crisp 1990s on-camera direct-flash color on modern everyday surfaces (stainless steel, ceramic tiles, terrazzo, glass, clean color accents) plus ~10% bright geometric monochrome easter eggs. Strictly zero human faces, zero hands, zero text/logos, and zero gloomy decay props.
- **Visual verbs over static still lifes**: Ordinary still lifes look pleasant but fail to spark association. The Visual Director constrains outputs to three tension-carrying structures: Mild Surreal Wit, Macro Tipping Points, and Simple Anomalies.
- **Single-GPU co-located architecture (pure Apache-2.0)**:
  - **Stage 1 (Visual Director)**: `Qwen/Qwen3-4B` fine-tuned via SFT + DPO to translate any question into a crisp visual-verb photography prompt (< 0.5 s warm).
  - **Stage 2 (Darkroom Generator)**: `black-forest-labs/FLUX.2-klein-4B` (4-step distilled, Apache-2.0; verified at **4.85 GB VRAM** in 4-bit NF4) paired with a dual-trigger darkroom style LoRA.
- **Clean Apache-2.0 data lineage**: All training images and director datasets are produced exclusively from permissive Apache-2.0 open weights (or creator-owned / CC0 originals), with zero closed-model distillation.

## Current Baseline (`v0.1`)

See [EVAL_REPORT.md](./EVAL_REPORT.md) for the full 10-probe capability audit on `black-forest-labs/FLUX.2-klein-4B` (4-step, 4-bit NF4):

| Capability Tier | Verified Behavior (`FLUX.2-klein-4B` 4-step NF4) |
| --- | --- |
| Mild Surreal Wit (e.g., plug into fresh orange, melting ice on open envelope) | High fidelity and strong instant-film lighting in 4 steps |
| Macro State & Geometric B&W (e.g., half-open red can, sunlit pool ladder, tennis court net shadow) | High fidelity, sharp flash speculars and tactile grain |
| Micro-fluid & Multi-object Ordinal Mechanics (e.g., surface-tension meniscus, exact switch order) | Low fidelity at 4B scale; excluded from Visual Director target space |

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
