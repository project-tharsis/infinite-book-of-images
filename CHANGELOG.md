# Changelog

Public release milestones and documented evaluation checkpoints for **Infinite Book of Images**.

## [0.1.1] - 2026-12-05

- Completed `exp-002` L4 head-to-head evaluation ([EVAL_REPORT.md](./EVAL_REPORT.md)): verified `0/10` white border leaks on both Apache-2.0 bases, measured `2.12 s` warm latency at full BF16 (`14.87 GB` VRAM, `7/10` visual-hook hits) for `black-forest-labs/FLUX.2-klein-4B` vs `7.77 s` (`6/10` hits) for `Tongyi-MAI/Z-Image-Turbo`, and finalized `FLUX.2-klein-4B` as the primary online image base.

## [0.1.0] - 2026-12-05

- Published initial project specification ([SPEC.md](./SPEC.md)) defining the pure-image instant-film oracle, clean direct-flash + bright geometric B&W aesthetic, three visual-verb hook classes, and strict Apache-2.0 anti-distillation lineage.
- Published `v0.1` baseline open-weight evaluation ([EVAL_REPORT.md](./EVAL_REPORT.md)) confirming `black-forest-labs/FLUX.2-klein-4B` (4-step, 4-bit NF4) runs in 4.85 GB VRAM with strong fidelity on Mild Surreal Wit and Macro State hooks.
