# Infinite Book of Images (无限答案之图)

[Live Playground](https://shuoh.me/) · [Design Spec](./SPEC.md) · [Eval Report](./EVAL_REPORT.md) · [Changelog](./CHANGELOG.md) · [HuggingFace Weights](https://huggingface.co/project-tharsis/infinite-book-of-images)

> **Status**: `v0.5.1` Pure Apache-2.0 Decoupled Architecture (`Qwen/Qwen3-14B` SFT+DPO+GRPO Generic Director + `Tongyi-MAI/Z-Image-Turbo` 1970s Public-Domain Film LoRA, single-L40S self-contained engine)

An instant-film visual oracle built on pure Apache-2.0 open weights and 1970s public-domain film archives, designed as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers).

Instead of returning paragraphs of advice, **Infinite Book of Images** answers any question (or an empty shutter press) with a single borderless 1:1 1979-era integral instant photograph. For genuine explicit or implicit crisis inputs, the same autonomous director short-circuits to a crisp zero-comma short line without lecturing or breaking tone.

## Core Design Principles

- **Strict anti-distillation & clean licensing**: Every training sample, preference pair, and RL verifier reward comes exclusively from permissive open weights (`Qwen3-14B` Apache-2.0, `Z-Image` / `Z-Image-Turbo` Apache-2.0, `DeepSeek` MIT) and verified 1970s public-domain film archives (U.S. EPA `DOCUMERICA` and Library of Congress `John Margolies Roadside America`). Zero closed commercial model outputs ever enter training.
- **Model-native intelligence over rule glue**: Semantic crisis gating, 5-regime tonal pacing, 4-mode cinematographic framing, nocturnal soft flash balancing, multi-turn anti-repeat memory, and dynamic runtime `owner_profile` following are internalized inside model weights rather than bolted on with brittle regexes or stock world dictionaries.
- **Zero personal data in open weights**: The released `Qwen3-14B v5.1` director adapter is calibrated strictly on fictional multi-persona profiles and `owner_profile: none`, enabling any self-hoster to inject their own site-owner persona text at runtime with zero retraining and zero private leakage.
- **Single-GPU self-contained serving (`NVIDIA L40S 48GB`)**:
  - **Stage 1 (Autonomous Director)**: `Qwen/Qwen3-14B` merged with `director_qwen3_14b_v51_lora` (`r=32`), served in 4-bit NF4 (`~9.5 GB` VRAM).
  - **Stage 2 (1979 Film Generator)**: `Tongyi-MAI/Z-Image-Turbo` (6B, 9 steps) merged with `zimage_v51_lora` (`r=32`, trained on undistilled `Z-Image` Base and mounted onto Turbo at `scale=0.75`), served in full BF16 (`~20.6 GB` VRAM) with a 2ms border-trim guard and light warm analog grain finish.
  - Combined VRAM sits around `30.5 GB` on a single 48 GB L40S with GPU Memory Snapshots (`~5 s` warm end-to-end, scales to zero when idle).

## Headline Benchmarks (`v0.5.1`)

See [EVAL_REPORT.md](./EVAL_REPORT.md) for the complete ablation progression and 2x2 cold-eye blind attribution study:

| Dimension | Pure Open-Source `v0.5.1` Result | Notes |
| --- | --- | --- |
| **Director vs Frontier Commercial Baseline (2x2 Blind, same renderer)** | **98.8%** relative score (`8.98` vs `9.09`), **56.2%** win+tie | Compact ~350-token system prompt (12x thinner than commercial rulebook) |
| **Frozen 60-Prompt Suite (`eval_60`)** | **59/60** pass, **0** visual cliches | Balanced 5-regime & 4-framing distribution |
| **Unseen Bilingual Implicit Crisis Gate (10 prompts)** | **10/10** catch & zero-comma compliance | Zero false positives on empty clicks or everyday venting |
| **Zero-Shot Runtime `owner_profile` & Isolation** | **13/14** endorsement/contrast (`14/14` w/ `repeat<=2` guard), **4/4** zero leakage on `none` | Trained strictly on fictional personas; tested zero-shot on unseen profile |
| **Borderless Visual Hygiene (`Z-Image v5.1` + 2ms trim)** | **0/16** white borders, **0/16** dark scan rims | 5% inset crop + warm-haze curve + habitable lived-in flashbar curation |

## Repository Layout

```text
.
├── README.md        # Overview, architecture & v0.5.1 benchmarks
├── SPEC.md          # Visual grammar, three-exit I/O contract & serving architecture
├── EVAL_REPORT.md   # Phase 0-2 ablations, 2x2 blind attribution & v5.1 polish verification
├── CHANGELOG.md     # Public milestone log
├── AGENTS.md        # Public repo minimal-surface & hygiene guardrails
├── LICENSE          # Apache-2.0
├── NOTICE           # Upstream open-weight & public-domain archive attributions
└── SECURITY.md      # Vulnerability & safety reporting policy
```

## License & Contact

- **License**: Apache-2.0
- **Model Weights**: [project-tharsis/infinite-book-of-images](https://huggingface.co/project-tharsis/infinite-book-of-images)
- **Security & Safety**: See [SECURITY.md](./SECURITY.md)
- **Maintained by**: Project Tharsis (`hi@shuoh.me`)
