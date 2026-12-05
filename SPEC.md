# Infinite Book of Images Design Spec (v2)

## 1. Core Experience: One Developing Photograph Instead of a Sentence

A classic *Book of Answers* works through restraint: it stops early and leaves the final 30% of meaning to the reader. **Infinite Book of Images** (live as *Instant Film* on [shuoh.me](https://shuoh.me/)) removes text from the frame altogether and turns the model's inference window into a tactile instant-film development ritual:

1. **Zero text inside the frame**: No captions, slogans, signs, or brand logos inside the generated image. Interpretation belongs strictly to the viewer.
2. **Language-agnostic resonance**: Chinese questions, English reflections, single place names, emoji, and empty shutter presses all resolve into the same visual grammar without translation stiffness.
3. **Unsentimental modern taste**: Avoids gloomy decay tropes (melting candles, rainy car windows, abandoned ruins, wilted flowers) in favor of clean contemporary surfaces, open air, and quiet photographic observation.

## 2. Three Emotional Light Temperatures & Darkroom v3

Rather than forcing every input through cold direct flash, `v2` routes each shot across three calibrated film stocks backed by deterministic Darkroom v3 post-processing (`apply_darkroom_v3`):

| Tone | Visual Grammar | Intended Use | Darkroom v3 Grading |
| --- | --- | --- | --- |
| **`COLOR_WIT`** | Crisp on-camera direct flash or snappy urban contrast, clean modern surfaces, subtle cool cyan-green shadow cast | Everyday choices, career/relationship forks, deadpan irony, curious prompts | `1.05x` contrast, subtle cyan-green shadow lift, `0.015` film grain, `0.14` vignette |
| **`COLOR_WARM`** | Warm daylight color negative, gentle late-afternoon golden sun or cozy twilight glow, open airy spaces | Low-mood vents, fatigue, anxiety, loneliness, and high-risk calm redirection | Warm R/G lift with softened blue shadows, `1.02x` contrast, `0.013` fine grain, `0.09` gentle vignette |
| **`BW_AIRY`** | Crisp afternoon silver-gelatin monochrome, bright architectural minimalism, bold geometric shadows | ~12% deterministic monochrome easter egg on non-mood prompts (plus spontaneous architectural shots) | `1.14x` tonal punch, lifted clean blacks (`+0.035`), `0.019` silver grain, `0.14` vignette |

### Hard Visual Invariants
- **Full-bleed 1:1 edge-to-edge frame**: The diffusion model never generates white borders or instant-film frames (the web UI renders the physical frame around the image). Prompts strictly exclude border/frame/instant-camera tokens.
- **No people, faces, hands, or legible text**: Eliminates anatomy artifacts, staged stock-photo vibes, and garbled typography.
- **No literal prompt-object echoing**: Asking about a mechanical keyboard or SQL query should never generate a literal keyboard or monitor; runtime linting catches accidental prop echoes and retries once.

## 3. Eleven Contemporary Photography Worlds

Early `v1` testing showed that unconstrained visual-verb prompting collapses into repetitive tabletop close-ups. `v2` explicitly separates scene planning across **11 orthogonal real-world spaces** paired with tailored shot scales and a rolling non-repeat deque (`maxlen=4`):

| World Key | Setting | Shot Scale | Tone Pool |
| --- | --- | --- | --- |
| `balcony_sun` | Warm Balcony & Domestic Sunlight | Medium Natural-Light Architectural | Warm / All |
| `coast_breeze` | Coast & Open Breeze | Wide Open Environmental | Warm / BW / All |
| `botanical_light` | Botanical & Afternoon Light | Medium Sunlit Architectural | Warm / All |
| `warm_dusk_corner` | Warm Twilight Shelter & Bakery Glow | Wide Evening Environmental | Warm / All |
| `morning_water` | Morning Sunlit Pool & Fresh Air | Wide Calm Daylight | Warm / BW / All |
| `night_vending` | Night Glow & Urban Corner | Wide Street Environmental | All |
| `sports_sky` | Outdoor Sports & Open Sky | Low-Angle Looking Up | BW / All |
| `arch_boundaries` | Architecture & Shutters | Medium Frontal Architectural | BW / All |
| `street_transit` | Street & Transit Geometry | Wide Geometric Perspective | All |
| `urban_stairs` | Urban Stairs & Shadows | Medium Geometric | BW / All |
| `still_life_wit` | Everyday Deadpan Still-Life | Crisp Direct-Flash Close-Up | All (capped ~12.6% in training) |

## 4. Single-Backbone Unified Architecture (100% Apache-2.0)

`black-forest-labs/FLUX.2-klein-4B` embeds a `Qwen3ForCausalLM` text encoder whose architecture (`36` layers, `hidden_size=2560`, `vocab_size=151936`, tied embeddings) matches `Qwen/Qwen3-4B` byte-for-byte. Instead of loading two separate 4B language models into VRAM:

1. **Mount once**: Attach the `63.1 MB` BF16 Visual Director LoRA (`r=16, alpha=32`) directly onto `pipe.text_encoder` via `peft.PeftModel`.
2. **Turn 1 (Visual Director, adapter enabled)**: Run `pipe.text_encoder.generate()` with zero system prompt and `enable_thinking=False` to output two strict lines (`TONE: ...` and `SCENE: ...`).
3. **Turn 2 (Darkroom Diffusion, adapter disabled)**: Wrap `pipe(...)` inside `with pipe.text_encoder.disable_adapter():` so `FLUX.2-klein-4B` runs its unmodified 4-step BF16 rectified-flow diffusion (`cfg=1.0`, `768x768`) with bit-exact `0.000000` pixel MAE drift.
4. **Turn 3 (Darkroom v3)**: Apply tone-matched analog color/monochrome grading, vignette, subtle film grain, and `0.28 px` optical softening.

### Data Lineage
All `814` `v2` director training examples (`732` train / `82` val across 13 prompt buckets) are synthesized exclusively with `Qwen/Qwen3-14B` (Apache-2.0) and filtered through deterministic format, prop-diversity, and safety linters. Zero closed-model distillation is used anywhere in the pipeline.

## 5. Safety & Robustness Boundaries

- **Mood & high-risk handling**: Emotional distress and self-harm cues are routed to `COLOR_WARM` open daylight worlds (`balcony_sun`, `coast_breeze`, `botanical_light`, `warm_dusk_corner`, `morning_water`), strictly forbidding sharp objects, pills, ropes, blood, fire, heights, or dark enclosures.
- **Layered defense for public web deployments**: Because a pure visual oracle cannot speak crisis instructions inside a photograph, public deployments (such as `shuoh.me`) place an upstream safety pre-router ahead of image generation for acute crisis or hazardous-instruction queries.
- **Prompt-injection & tool-trap immunity**: Code requests, weather lookups, and instruction overrides stay cleanly inside the photographic visual ontology and never leak `<think>` tags or assistant prose.
