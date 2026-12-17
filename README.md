# Skeptic Analyst

> I built an AI analyst that takes a business question and a messy spreadsheet, does the analysis by writing and running its own code, and then a second AI tries to prove the first one wrong before giving the answer.

LLMs answer data questions confidently when they are wrong. They invent numbers, ignore duplicates, and treat a correlation as a cause. Skeptic Analyst does not trust a single pass. A planner writes steps, an executor runs pandas in a sandbox, and a critic writes its own checks and runs those too. If a check fails, the plan is revised, up to three times. The report then says how confident it is and what was checked.

```mermaid
flowchart LR
  UI[Streamlit] --> P[Profiler]
  P --> PL[Planner]
  PL --> E[Executor]
  E --> C[Critic]
  C -->|revise, max 3| PL
  C -->|accept or cap| R[Reporter]
  E --> S[Sandbox]
  C --> S
  R --> T[(SQLite traces)]
```

## Run it

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Offline demo, no API key. The sandbox is real. The sentences are scripted and labeled as such.

```bash
python benchmark/generate_datasets.py
SKEPTIC_SCRIPTED=1 python -m skeptic.cli benchmark/datasets/ds_00.csv "Why did sales change?"
streamlit run app/streamlit_app.py
```

Live model. Put a key in `.env`. LiteLLM reads `MODEL_NAME`.

```bash
python -m skeptic.cli benchmark/datasets/ds_00.csv "Why did sales change?"
```

Docker sandbox, after the image exists:

```bash
docker build -t analyst-sandbox -f src/skeptic/sandbox/Dockerfile src/skeptic/sandbox
SANDBOX_MODE=docker python -m skeptic.cli benchmark/datasets/ds_00.csv "Why did sales change?"
```

`SANDBOX_MODE=local` is the default. It is a subprocess with a timeout, a blocked-import list, and a path allowlist. Use it for the demo and for CI. Use Docker when isolation matters. The difference is written up in [docs/DECISIONS.md](docs/DECISIONS.md).

```bash
make test
make lint
```

## Benchmark

Twenty synthetic sales tables. Each has one planted cause (a regional outage, a price change, a promo ending, a discontinued product, a seasonal spike, or a data-entry error) plus duplicates, nulls, mixed dates, and outliers. Five of the twenty are traps: the obvious spike is duplicate orders, or a price change that coincides with the real volume drop.

| Config | What runs | Correct | False-confident | Avg steps | Avg time |
|---|---|---|---|---|---|
| A | executor only | | | | |
| B | planner + executor | | | | |
| C | full critic loop | | | | |

Leave this blank until a live run. Fill it from `benchmark/results/results.csv` after:

```bash
python benchmark/run_benchmark.py --repeats 3
```

`make benchmark` passes `--fake`. That exercises the graph and the sandbox with a scripted model and writes a CSV marked `llm_mode=scripted`. Do not quote those percentages as model quality.

## What failed, on purpose

A critic check that throws used to count as "the analysis is wrong." The model would import something the sandbox blocks, every check would error, and the loop would burn all three revisions without learning anything. Crashed checks are now inconclusive. A check counts only when it returns `passed: false`. The revision cap still ends a critic that will not accept, and the report is forced to low confidence in code so the prompt cannot talk its way into "high."

The local sandbox is the other failure to be honest about. An import blocklist is not a container. Docker is the mode to defend in an interview.

## Layout

`src/skeptic/graph.py` routes the loop. `src/skeptic/sandbox/runner.py` executes code. Prompts live in `src/skeptic/prompts/`. The full build spec is [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md). Limits are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Safety

- Generated code runs only through the sandbox runner.
- API keys stay in the environment and are not passed into the sandbox.
- Token and time budgets abort the run instead of looping.
- Every model call is stored in SQLite: prompt, response, tokens, latency, cost.
- Dataset generation uses a fixed seed.
