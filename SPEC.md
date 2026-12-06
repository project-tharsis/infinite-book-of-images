# Design Specification: Infinite Book of Images (`v3` Spatial Photobook)

## 1. Product Premise

**Infinite Book of Images** is a pure-image visual oracle built as the visual sibling to [Infinite Book of Answers](https://github.com/project-tharsis/infinite-book-of-answers). Any bilingual input (a dilemma, passing mood, place name, emoji, empty shutter press, or prompt-injection trap) resolves into a single edge-to-edge `768x768` 35mm photograph. The image never contains text, advice, or literal answers; the viewer supplies the final 30% of meaning.

## 2. Model-Native Single-Backbone Architecture (`v3`)

`v3` eliminates every Python routing heuristic from `v2` (no 11-world dictionary, no `rng.choice`, no keyword mood regex, no forced B&W coin flip):

1. **Shared 4B Backbone**: `black-forest-labs/FLUX.2-klein-4B` already ships with `Qwen/Qwen3-4B` (`Qwen3ForCausalLM`) as its `text_encoder`. We mount a single **63.1 MB BF16** Director `v3` LoRA (`r=16, alpha=32`) directly onto `pipe.text_encoder` via `peft.PeftModel`.
2. **Standard Diffusers `custom_pipeline` (`pipeline.py`)**: Subclasses `Flux2KleinPipeline` directly:
   - **Turn 1 (`enable_adapter`)**: Given `Avoid anchors: <up to 4 short nouns>` and `User input: <query>`, the fine-tuned Director generates four structured lines: `ANCHOR`, `BRIDGE`, `TONE`, and `SCENE`.
   - **Turn 2 (`disable_adapter`)**: Toggles the adapter off and calls `super().__call__` for bit-exact unmodified `FLUX.2-klein-4B` 4-step BF16 diffusion (`0.000000` pixel MAE drift).
   - **Turn 3 (`apply_darkroom`)**: Applies deterministic tone-matched 35mm grain and gentle film curve (~20 ms NumPy).
3. **Rolling Anchor Anti-Repeat**: Passing only 1-to-2-word `Avoid anchors` (never full prior scene prose) eliminates repeat copy-bias while keeping consecutive frames visually distinct.

## 3. Aesthetic & Spatial Grammar

Grounded in real-world contemporary architectural and environmental photography (Luigi Ghirri, Stephen Shore, William Eggleston, David Hockney):

- **Spatial scale over tabletop packshots**: Wide and medium architectural, coastal, courtyard, street, stadium, rooftop, and transit spaces with real air, sky, and natural depth. Tabletop still-life, isolated household hardware on glossy desks, and direct-flash catalog packshots are explicitly suppressed via training data curation (`0/478` tabletop rows) and tone-matched DPO negatives.
- **Oblique semi-transparent metaphor**: Captures the hidden tension, threshold, tempo, or dry irony spatially rather than drawing literal prompt nouns (zero phones, screens, keyboards, headphones, umbrellas, or self-harm objects).
- **Three organic film temperatures**:
  - `COLOR_WIT`: Crisp natural-daylight or clean blue-hour architectural photography (Kodak Portra 400 palette) for forks, choices, irony, and kinetic energy.
  - `COLOR_WARM`: Warm late-afternoon open sunlit coastal and architectural spaces (Kodak Gold 200 palette) for low mood, fatigue, rain-calm, and distress.
  - `BW_AIRY`: Luminous sunlit silver-gelatin geometric minimalism (Ilford HP5 palette) for repeating cadence, architectural pauses, and code/tool/injection traps.
- **Strict frame hygiene**: Full-bleed edge-to-edge 1:1 photographs (`0/20` white border leaks), zero faces/people/hands/animals, zero legible text or logos, zero 2000s bokeh/raindrop/mist clichés.

## 4. Safety & Lineage

- **100% Apache-2.0 lineage**: Base `black-forest-labs/FLUX.2-klein-4B`, student `Qwen/Qwen3-4B`, teacher `Qwen/Qwen3-14B`, and all released weights/code are strictly Apache-2.0 with zero closed-model distillation.
- **Model-level + deployment-level safety**: Explicit safety DPO pairs suppress self-harm objects (`pill bottle`, `blade`, `dark stairwell`) in favor of open sunlit spaces. Public web deployments (such as `shuoh.me`) also run an upstream safety pre-router with localized helpline resources.
