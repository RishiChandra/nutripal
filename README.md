# Nutri Pal

Audio-first nutrition assistant. This repo houses the **photo -> macro subagent**: it estimates
a meal's macros from photo(s) (+ optional notes) using one multimodal model run in three
prompted passes, with deterministic nutrition-DB lookups and arithmetic **between** the passes.

See [`CLAUDE.md`](CLAUDE.md) for design context and
[`docs/photo_subagent_prompts.md`](docs/photo_subagent_prompts.md) for the full pass-by-pass spec.

## Layout

```
src/nutripal/
  config.py            # settings: API keys, model and effort per pass, cache path
  schemas/             # Pydantic contracts for each pass and the meal report
  model/               # the three prompted passes and the Anthropic runner
  nutrition/           # USDA FoodData Central lookups, matching, cache, scaling, totals
  gate.py              # the clarification gate: which questions to ask, if any
  analyze.py           # analyze_meal: photos (+ notes) -> macros, end to end
  benchmark/           # Nutrition5k benchmark harness
scripts/               # run_meals.py (live run), benchmark_nutrition5k.py
docs/                  # design spec, rendered diagram, benchmark results
tests/                 # pytest suite (USDA and the model are mocked)
```

## Setup

Requires Python >= 3.11.

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
cp .env.example .env    # then fill in the two API keys
uv run pytest
```

Or with venv + pip:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
pytest
```

## Status

- Phase 0 - scaffolding + schemas (done)
- Phase 1 - deterministic layer: USDA FoodData Central client, matching, cache, scaling, swing
  (done)
- Phase 2 - the three model passes + pipeline, `analyze_meal` (done; run live on two stock
  images, real meal photos still to come)
- Phase 3 - Nutrition5k benchmark harness (done; on 100 plates the calorie error is 33%, against
  65% for always guessing the average plate; see
  [`docs/benchmark_nutrition5k.md`](docs/benchmark_nutrition5k.md))
- Phase 4 - compiler agent (not started)
- Phase 5 - orchestrator + voice loop (not started)
