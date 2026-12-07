# Design Specification: Infinite Book of Images (`v4` 35mm Photobook)

## 1. Product Premise

**Infinite Book of Images** is a pure-image visual oracle built as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers). Any bilingual input (a dilemma, passing mood, dining question, place name, emoji, empty shutter press, or prompt-injection trap) resolves into a single edge-to-edge `768x768` 35mm photograph. The image contains no text, no advice, and no literal visual riddles; it holds the emotional temperature and time-of-day atmosphere of the prompt while leaving the final 20% of meaning to the viewer's own projection.

## 2. Single-Backbone Model-Native Architecture (`v4`)

1. **Shared 4B Backbone**: `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0) ships with `Qwen/Qwen3-4B` (`Qwen3ForCausalLM`, Apache-2.0) as its built-in `text_encoder`. We mount a single **63.1 MB BF16** Director `v4` LoRA (`r=16, alpha=32`, target `q/k/v/o/gate/up/down`) directly onto `pipe.text_encoder` via `peft.PeftModel`.
2. **Standard Diffusers `custom_pipeline` (`pipeline.py`)**: Subclasses `Flux2KleinPipeline` directly:
   - **Turn 1 (`enable_adapter`)**: Given `Avoid regimes: <recent regime or none>`, `Avoid anchors: <up to 4 short nouns>`, and `User input: <query>`, the fine-tuned Director emits four structured lines: `REGIME`, `ANCHOR`, `MOOD`, and `SCENE`.
   - **Turn 2 (`disable_adapter`)**: Disables the adapter and calls `super().__call__` for bit-exact unmodified `FLUX.2-klein-4B` 4-step BF16 diffusion (`0.000000` pixel MAE drift).
   - **Turn 3 (`apply_darkroom`)**: Applies Darkroom v4 deterministic regime-matched 35mm film tone curves, subtle vignetting, and midtone-weighted analog grain (~20 ms NumPy).
3. **Gateway-Safe Cross-Regime Anti-Repeat**: Consecutive draws encode both regime and anchor into a compact `<= 32` character `world_key` (`<regime_code>__<anchor_slug>`), allowing stateless frontends to drive both cross-regime switching (`0/9` consecutive regime repeats) and 4-frame anchor de-duplication.

## 3. Empirical Aesthetics & Five 35mm Film Regimes

Designed around two principles from empirical aesthetics:
- **PIA Pleasure-Interest Dual-Pathway (Graf & Landwehr, 2015)**: 35mm photography carries a documentary "burden of truth". Every frame must first pass 0.5-second intuitive fluency (100% physically plausible lighting, scale, and geometry; zero floating objects, eerie night-ritual clichés, or broken 4-step shapes) before inviting aesthetic interest.
- **Projection Over Visual Riddles (Giora Optimal Innovation)**: Rather than forcing wordplay puns or drawing literal prompt nouns (food, cutlery, snowflakes, keyboards), the Director matches emotional energy and time-of-day mood (e.g., warm blue-hour light for evening dining questions, open sunlit breathability for stress or fatigue) and leaves interpretive space open.

| Regime | Target Share | Photographic Lineage & Mood | Darkroom v4 Profile |
| --- | --- | --- | --- |
| `QUIET_WONDER` | ~22% | Luigi Ghirri inspired physically grounded stillness, pastel daylight airiness, open horizons and quiet architectural pauses | Portra 400 pastel curve, lifted shadows, gentle bloom (`alpha=0.04`), grain `0.013` |
| `WARM_EVENING` | ~23% | Saul Leiter / CineStill 800T blue-hour and calm evening warmth: lit corner diner windows, harbor ferries, warm twilight streets | Warm tungsten highlights with clean indigo shadows, grain `0.015` |
| `SUNLIT_ALIVE` | ~25% | Stephen Shore / Kodak Gold 200 cross-season, cross-geography vitality: sunlit stone alleys, greenhouses, orchards, coastal terraces | Neutral-vivid Kodak Gold curve (`sat=1.00`), crisp focus, grain `0.012` |
| `PLAYFUL_GLANCE` | ~20% | Observant candid documentary wit: vivid everyday geometry, coastal mailboxes, light color pops, occasional distant animal silhouettes (never on dining prompts) | Kodak Portra 400 clean daylight, crisp focus, grain `0.012` |
| `BW_AIRY` | ~10% | Ilford HP5 sunlit high-key silver-gelatin photography with clear subject or motion (coastal cliff roads, sailboat masts, wind-bent groves, never blank empty stairs) | High-key silver-gelatin curve, grain `0.018` |

## 4. Safety, Hygiene & Open-Weight Lineage

- **Frame hygiene**: Full-bleed edge-to-edge 1:1 composition (`0/60` white border leaks; prompts strictly exclude border/frame/trademark camera tokens), zero human faces or hands, zero legible text or logos, zero weapons/pills/self-harm objects, and zero prompt-injection echo.
- **Strict same-regime RPO-DPO**: Preference pairs are strictly matched within the same `REGIME` so preference optimization improves visual coherence, time-of-day fidelity, and anti-repeat compliance without collapsing minority regimes (`BW_AIRY` remains balanced at ~15%).
- **100% open-weight lineage**: Base `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0), student `Qwen/Qwen3-4B` (Apache-2.0), offline teacher synthesis via MIT-licensed DeepSeek open weights, and zero closed-source model distillation.
- **Multi-layer safety**: Production web deployments (such as `shuoh.me`) combine a bilingual edge pre-router with a ~65 ms single-forward base-weight implicit crisis classifier that redirects acute distress inline to text-mode crisis support without rendering images.
