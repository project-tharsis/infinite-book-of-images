# Changelog

Public release milestones and documented evaluation checkpoints for **Infinite Book of Images**.

## [0.2.0] - 2026-12-05

- Trained Visual Director v1 (`Qwen/Qwen3-4B` BF16 LoRA SFT, zero system prompt, pure Apache-2.0 `Qwen/Qwen3-14B` grounded synthesis across `570` rows, `68.1%` outdoor/urban public spaces, `29` surfaces, `148` everyday contemporary objects).
- Verified end-to-end on 20 unseen probes (`Qwen3-4B` Director v1 -> `FLUX.2-klein-4B` full BF16 on NVIDIA L4): `eval_loss = 1.0369`, `20/20` strict format pass, `18/20` automated linter pass, `0/20` white border leaks, and `2.24 s` warm image latency ([EVAL_REPORT.md](./EVAL_REPORT.md)).
- Documented `v1` serving & `v2` roadmap: 12% `MODE: BW` prefix-forcing, GGUF `Q4_K_M` export (`< 0.5 s` Director target), runtime linter 1-shot retry, and `v2` diversity/DPO polish.

## [0.1.1] - 2026-12-05

- Completed `exp-002` L4 head-to-head evaluation ([EVAL_REPORT.md](./EVAL_REPORT.md)): verified `0/10` white border leaks on both Apache-2.0 bases, measured `2.12 s` warm latency at full BF16 (`14.87 GB` VRAM, `7/10` visual-hook hits) for `black-forest-labs/FLUX.2-klein-4B` vs `7.77 s` (`6/10` hits) for `Tongyi-MAI/Z-Image-Turbo`, and finalized `FLUX.2-klein-4B` as the primary online image base.

## [0.1.0] - 2026-12-05

- Published initial project specification ([SPEC.md](./SPEC.md)) defining the pure-image instant-film oracle, clean direct-flash + bright geometric B&W aesthetic, three visual-verb hook classes, and strict Apache-2.0 anti-distillation lineage.
- Published `v0.1` baseline open-weight evaluation ([EVAL_REPORT.md](./EVAL_REPORT.md)) confirming `black-forest-labs/FLUX.2-klein-4B` (4-step, 4-bit NF4) runs in 4.85 GB VRAM with strong fidelity on Mild Surreal Wit and Macro State hooks.
