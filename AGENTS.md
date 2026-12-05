# Repository Guidelines (`AGENTS.md`)

This repository (`project-tharsis/infinite-book-of-images`) is the **minimal public release showcase** for **Infinite Book of Images**.

## Rules for Contributors and Agents

1. **Keep This Repo Minimal**: Only release documentation (`README.md`, `SPEC.md`, `EVAL_REPORT.md`, `CHANGELOG.md`, `AGENTS.md`), legal/security files (`LICENSE`, `NOTICE`, `SECURITY.md`), and minimal runnable inference configs belong here. Never commit raw training datasets, model binaries (`*.gguf`, `*.safetensors`, `*.bin`), notebooks, or private credentials.
2. **Trace Every Change**: Any update to specs, benchmarks, or release artifacts must include a dated entry in `CHANGELOG.md`.
3. **Apache-2.0 Lineage Only**: Do not propose or merge datasets, LoRAs, or evaluation labels derived from closed-source model outputs.
4. **Style & Safety**: Follow `SECURITY.md` for reporting safety issues. Keep documentation direct, factual, and free of trademark misuse.
