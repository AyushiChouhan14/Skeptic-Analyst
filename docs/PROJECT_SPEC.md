# Skeptic Analyst: Complete Project Guide

A multi-agent AI data analyst that writes and runs its own code, then has a second AI try to prove it wrong before showing you an answer.

**How to use this file:** save it in your repo as `docs/PROJECT_SPEC.md`. Section 6 contains the Cursor rules file and step-by-step prompts. Section 9 is your interview preparation.

---

## 1. Intro

### One line for HR
> "I built an AI analyst that takes a business question and a messy spreadsheet, does the analysis by writing and running its own code, and then a second AI tries to prove the first one wrong before giving the answer."

### The problem it solves
LLMs answer data questions confidently even when they are wrong. They hallucinate numbers, ignore duplicates, confuse correlation with causation, and silently drop rows. Companies cannot trust that. Skeptic Analyst fixes this by **never trusting a single pass**: every conclusion is challenged by an independent critic that runs its own checks.

### What makes it agentic (not chat-with-PDF)
| Chat-with-PDF | Skeptic Analyst |
|---|---|
| Retrieves text, then answers | Plans, writes code, executes it, reads errors, fixes |
| One pass | Loop: plan, execute, critique, revise |
| Cannot verify itself | Critic designs and runs its own verification code |
| No actions | Real tool use: sandboxed code execution |

---

## 2. What it does

### User flow
1. User uploads a CSV (or picks a demo dataset) and types a question: "Why did sales drop in March?"
2. **Planner** produces a step-by-step analysis plan.
3. **Executor** writes pandas code per step, runs it in a sandbox, fixes errors.
4. **Critic** attacks the draft findings with its own checks (duplicates, totals reconciliation, sample size, confounders).
5. If the critic finds a real problem, the loop runs again (max 3 rounds).
6. **Reporter** outputs a plain-English summary, charts, a confidence level and a "what I checked" list.

### MVP (build first)
- CSV upload, question box, live step viewer
- Planner, Executor, Critic, Reporter
- Docker sandbox for code
- 10 synthetic benchmark datasets with known answers

### Stretch features (only if time remains)
- Support for Excel and multiple tables (joins)
- Cost and token dashboard
- "Replay" mode: re-run a saved trace without calling the LLM
- Export report as PDF/Markdown

### Out of scope (say this in interviews, it shows judgment)
- Databases connected over the network
- Real-time data
- Fine-tuning any model

---

## 3. Free tech stack

Everything below is free. Free-tier limits change often, so check each provider's current page before you start.

| Layer | Choice | Why / free option |
|---|---|---|
| Language | Python 3.11+ | Standard for AI |
| LLM (primary) | Groq free tier (Llama 3.3 70B) or Google Gemini free tier | Fast, free API, supports tool/JSON output |
| LLM (offline fallback) | Ollama with Qwen2.5-Coder or Llama 3.1 8B | Runs locally, no limits, good for development |
| LLM abstraction | LiteLLM | One interface for all providers, so you can swap models and compare |
| Agent framework | LangGraph (open source) | Stateful graph with loops, the modern standard |
| Validation | Pydantic v2 | Forces structured, validated agent outputs |
| Data | pandas, numpy, scipy | Analysis and statistical tests |
| Charts | Plotly | Interactive, easy in Streamlit |
| Sandbox | Docker (free) | Isolated code execution |
| UI | Streamlit | Fast, free hosting on Streamlit Community Cloud |
| Storage | SQLite | Run traces, benchmark results |
| Tests | pytest | Unit tests for tools and graph |
| CI | GitHub Actions (free for public repos) | Lint and test on every push |
| Lint | ruff | Fast, free |
| Hosting demo | Hugging Face Spaces or Streamlit Community Cloud | Free public link for recruiters |

**Hosting note:** public free hosts usually cannot run Docker-in-Docker. For the public demo, use a restricted in-process executor (subprocess with a timeout, a blocklist of dangerous imports, and no network) and clearly label it "demo mode". Keep Docker mode for local runs and the benchmark. Be ready to explain this trade-off in interviews.

---

## 4. Architecture

### High-level diagram

```
                +--------------------+
                |   Streamlit UI     |
                | upload, question,  |
                | live step viewer   |
                +---------+----------+
                          |
                          v
+---------------------------------------------------------+
|                 LangGraph Orchestrator                  |
|                                                         |
|  [Profiler] -> [Planner] -> [Executor] -> [Critic]      |
|                    ^            |            |         |
|                    |            v            |         |
|                    |      (error? retry)     |         |
|                    |                         v         |
|                    +------ critique valid? ---+         |
|                                  | no issues            |
|                                  v                      |
|                             [Reporter]                  |
+----------------------+----------------------------------+
                       |
          +------------+-------------+
          v                          v
   Sandbox runner              Trace store (SQLite)
   (Docker, no network)        prompts, code, outputs,
                               tokens, cost, latency
```

### Components

**Profiler (no LLM needed for most of it):** reads the CSV and produces a data profile: columns, types, null counts, duplicate count, min/max, sample rows. This profile goes into every prompt. It is cheap, deterministic and prevents many hallucinations.

**Planner:** takes the question plus the profile and outputs a JSON plan: a list of steps, each with a goal and an expected output. Re-invoked with critique feedback if the critic rejects.

**Executor:** for each step, writes Python code, sends it to the sandbox, receives stdout, errors and generated files. On error it retries with the traceback (max 3 retries per step). Results are saved to state.

**Critic (the key differentiator):** receives the question, the plan, the code, the outputs and the draft findings. It must produce a list of **checks**, each one runnable code, such as "recompute total revenue from raw data and compare to reported total" or "check whether the March drop disappears after removing duplicate order IDs". The critic's checks are executed in the sandbox too. Final output is a verdict: `accept` or `revise`, with specific issues.

**Reporter:** writes the final answer from verified results only. Includes confidence (high/medium/low) with reasons, and lists the checks that passed and failed.

### State schema (the shared memory of the graph)

```python
from typing import TypedDict, Literal, Optional
from pydantic import BaseModel

class PlanStep(BaseModel):
    id: int
    goal: str
    expected_output: str

class StepResult(BaseModel):
    step_id: int
    code: str
    stdout: str
    error: Optional[str]
    artifacts: list[str]      # chart/csv file paths

class CriticCheck(BaseModel):
    description: str
    code: str
    passed: Optional[bool] = None
    evidence: str = ""

class Verdict(BaseModel):
    decision: Literal["accept", "revise"]
    issues: list[str]
    checks: list[CriticCheck]

class AgentState(TypedDict):
    question: str
    data_profile: dict
    plan: list[PlanStep]
    results: list[StepResult]
    draft_findings: str
    verdict: Optional[Verdict]
    revision_round: int       # stop at 3
    trace: list[dict]         # every LLM call: prompt, response, tokens, cost
    final_report: Optional[str]
```

### Control flow rules
- Executor step retries: max 3.
- Critic revisions: max 3. After that, the Reporter must output **low confidence** and list unresolved issues instead of looping forever.
- Total token and time budget per run. Abort gracefully when exceeded.

### Sandbox design
- `docker run --rm --network none --memory 512m --cpus 1 --pids-limit 128 --read-only --tmpfs /tmp -v <workdir>:/work:rw analyst-sandbox python /work/step.py`
- Image contains pandas, numpy, scipy, matplotlib or plotly only.
- 30 second timeout per execution.
- Only the working directory is mounted. No host paths, no secrets in environment variables.

---

## 5. GitHub repo map

```
skeptic-analyst/
├── README.md                  # pitch, demo GIF, results table, how to run
├── LICENSE                    # MIT
├── pyproject.toml             # dependencies, ruff and pytest config
├── .env.example               # GROQ_API_KEY=, GEMINI_API_KEY=, MODEL_NAME=
├── .gitignore
├── .cursor/rules/project.mdc  # Cursor rules (see section 6)
├── .github/workflows/ci.yml   # ruff + pytest
├── docs/
│   ├── PROJECT_SPEC.md        # this file
│   ├── architecture.png       # exported diagram
│   ├── DECISIONS.md           # design decisions log (great for interviews)
│   └── LIMITATIONS.md
├── src/skeptic/
│   ├── __init__.py
│   ├── config.py              # settings, model names, budgets
│   ├── llm.py                 # LiteLLM wrapper, retries, cost tracking
│   ├── state.py               # Pydantic models + AgentState
│   ├── graph.py               # LangGraph wiring and routing logic
│   ├── agents/
│   │   ├── profiler.py
│   │   ├── planner.py
│   │   ├── executor.py
│   │   ├── critic.py
│   │   └── reporter.py
│   ├── prompts/
│   │   ├── planner.md
│   │   ├── executor.md
│   │   ├── critic.md
│   │   └── reporter.md
│   ├── sandbox/
│   │   ├── runner.py          # docker runner + local restricted fallback
│   │   └── Dockerfile
│   ├── tracing.py             # SQLite trace store
│   └── cli.py                 # `python -m skeptic.cli data.csv "question"`
├── app/
│   └── streamlit_app.py       # UI
├── benchmark/
│   ├── generate_datasets.py   # makes synthetic datasets with known causes
│   ├── datasets/              # generated CSVs + answers.json
│   ├── run_benchmark.py       # runs configs A, B, C
│   ├── scoring.py             # correctness check
│   └── results/               # results.csv, charts
└── tests/
    ├── test_sandbox.py
    ├── test_profiler.py
    ├── test_graph_routing.py  # uses a fake LLM, no API calls
    └── test_scoring.py
```

---

## 6. Cursor build kit

### 6.1 Rules file: `.cursor/rules/project.mdc`
Copy this in as the first step so Cursor stays consistent. (Older Cursor versions use a `.cursorrules` file in the repo root with the same content.)

```
You are helping build "Skeptic Analyst", a multi-agent data analysis system.

STACK: Python 3.11, LangGraph, LiteLLM, Pydantic v2, pandas, Plotly, Streamlit, SQLite, Docker, pytest, ruff.

RULES:
- All agent outputs must be validated with Pydantic models. Never parse free text with regex.
- All LLM calls go through src/skeptic/llm.py. Never call a provider SDK directly elsewhere.
- Every LLM call is logged to the trace store with prompt, response, tokens, latency, cost.
- Never execute generated code outside the sandbox runner.
- No hardcoded API keys. Read from environment via config.py.
- Type hints everywhere. Small functions. Docstrings explaining WHY, not what.
- Every module gets at least one pytest test. Tests must not call real LLMs (use a FakeLLM).
- Keep prompts in src/skeptic/prompts/*.md, not inline.
- Retry and budget limits come from config.py, never magic numbers.
- Prefer clarity over cleverness. This code will be read by interviewers.
```

### 6.2 Build prompts (paste one at a time, test after each)

**Phase 0: scaffold**
> Create the repo structure from docs/PROJECT_SPEC.md section 5. Add pyproject.toml with the dependencies in section 3, a .env.example, a Makefile with targets `install`, `test`, `lint`, `run-ui`, `benchmark`, and a GitHub Actions workflow running ruff and pytest. Create empty modules with docstrings. Do not implement logic yet.

**Phase 1: LLM layer and tracing**
> Implement src/skeptic/llm.py: a function `call_llm(messages, response_model=None, temperature=0.2)` using LiteLLM with the model from config. If `response_model` is given, request JSON and validate with Pydantic; on validation failure retry up to 2 times by appending the validation error to the prompt. Log every call to SQLite via tracing.py (prompt, response, input/output tokens, latency, estimated cost 0 for free tiers). Add a `FakeLLM` for tests that returns queued responses. Write tests.

**Phase 2: sandbox**
> Implement src/skeptic/sandbox/runner.py with `run_code(code: str, files: dict[str, bytes]) -> RunResult(stdout, stderr, error, artifacts)`. Primary mode: Docker with `--network none`, memory 512m, cpus 1, pids-limit 128, read-only root, 30s timeout, mounted temp workdir. Fallback mode (env `SANDBOX_MODE=local`): subprocess with timeout, a blocklist for os/subprocess/socket/shutil imports checked via AST, and an empty environment. Write tests proving that network access, file reads outside workdir and infinite loops are blocked or killed.

**Phase 3: profiler and executor**
> Implement profiler.py producing a JSON data profile (shape, dtypes, null counts, duplicate rows, numeric describe, 5 sample rows, date column detection). Implement executor.py: given a PlanStep, profile and prior results, ask the LLM for Python code via prompts/executor.md, run it in the sandbox, and on error feed the traceback back for up to 3 retries. The code must load the CSV from /work/data.csv and print findings as JSON to stdout. Write tests with FakeLLM.

**Phase 4: planner and graph (no critic yet)**
> Implement planner.py (question + profile -> list[PlanStep] as validated JSON) and graph.py with nodes profiler -> planner -> executor loop over steps -> reporter. Implement a basic reporter. Add cli.py so I can run `python -m skeptic.cli data.csv "question"`. Print each step live.

**Phase 5: the critic and revision loop**
> Implement critic.py. Input: question, plan, code, outputs, draft findings. The LLM must return a Verdict with 3 to 6 CriticChecks, each with runnable pandas code that independently tests the claim (reconcile totals, check duplicates, check whether the effect survives removing outliers, check group sample sizes, check for time-period confounders). Execute each check in the sandbox, record passed/evidence, then decide accept or revise. Add conditional edges in graph.py: revise -> planner with critique appended, max 3 rounds (from config). After max rounds, route to reporter with low-confidence flag.

**Phase 6: reporter and UI**
> Implement reporter.py to write the final answer from verified results only, with confidence level and the list of passed/failed checks. Build app/streamlit_app.py: upload CSV or choose demo dataset, question input, live stream of agent steps in expanders (plan, code, output, critic checks), final report with Plotly charts, and a sidebar showing tokens, time and number of revision rounds.

**Phase 7: benchmark**
> Implement benchmark/generate_datasets.py creating 20 synthetic datasets. Each starts from a clean sales table (date, region, product, units, price, order_id) and injects: one known root cause (for example region X drops 30% in month M, or a product price change, or a promo ending), plus noise (duplicates, nulls, mixed date formats, outliers) and optionally a decoy correlation. Save answers.json with the true cause. Implement scoring.py using an LLM-as-judge plus keyword check to see if the final report names the true cause. Implement run_benchmark.py running three configs: A executor only, B planner+executor, C full with critic. Output results.csv and a bar chart.

**Phase 8: polish**
> Add README with pitch, GIF placeholder, results table and limitations. Add DECISIONS.md with entries for each major design choice. Make sure `make test` and `make lint` pass and the CI is green.

### 6.3 Acceptance checklist (tell Cursor to verify)
- [ ] `make test` passes with no network access
- [ ] Sandbox tests prove network and file isolation
- [ ] Graph routing test proves the revision cap works
- [ ] A full run on a demo dataset completes under the budget
- [ ] Benchmark script produces results.csv

---

## 7. Evaluation plan

**Dataset design.** 20 synthetic datasets, each with a known cause (price change, regional outage, promo end, product discontinuation, seasonal pattern, data entry error) and injected noise. Add 5 "trap" datasets where the obvious answer is wrong (a decoy correlation, or duplicates inflating a month).

**Configurations**
- A: executor only (single pass)
- B: planner + executor
- C: full system with critic loop

**Metrics:** correctness (does the report name the true cause), false confidence rate (high confidence but wrong), steps, tokens, latency.

**Reporting.** A table in the README:

| Config | Correct | False-confident | Avg steps | Avg time |
|---|---|---|---|---|
| A | _fill in_ | _fill in_ | | |
| B | _fill in_ | _fill in_ | | |
| C | _fill in_ | _fill in_ | | |

Run each config 3 times per dataset and average, because LLM outputs vary. Report honestly, even if the critic helps less than expected. An honest "+9 points, with these failure modes" beats a fabricated large number.

---

## 8. Safety and engineering quality
- Sandbox isolation (network off, memory/CPU/time limits, read-only filesystem).
- Never put API keys in the sandbox environment.
- Budget caps on tokens and wall-clock time.
- Full trace logging for debugging and reproducibility.
- Fixed random seeds in dataset generation.
- Data privacy note: uploaded CSVs are processed locally and sent to the LLM provider as summaries and code outputs. Warn users not to upload sensitive data to public demos.

---

## 9. Interview preparation

### 9.1 The 30-second pitch
"LLMs are confident but often wrong on data questions. I built a system where one agent plans and writes analysis code that runs in a sandbox, and a separate critic agent designs its own verification checks and tries to disprove the result. On my benchmark of 20 synthetic datasets, adding the critic improved correct conclusions from X% to Y%, and it cut confident-but-wrong answers from A% to B%."

### 9.2 The 2-minute walkthrough
1. Problem: trust in LLM analytics.
2. Architecture in one breath: profile, plan, execute, critique, report.
3. The interesting part: critic executes independent checks rather than just "re-reading".
4. Evidence: benchmark numbers and the ablation.
5. Honest limits: synthetic data, small benchmark, cost.

### 9.3 Concepts you must be able to explain simply
- **Agent vs LLM call:** an agent has a loop, tools and state; it decides next actions based on observations.
- **Tool use / function calling:** the model outputs a structured request, your code executes it and returns the result.
- **Stateful graph (LangGraph):** nodes are steps, edges are transitions, state is shared memory; conditional edges enable loops.
- **Structured output:** forcing JSON that matches a schema, then validating. Reduces parsing errors.
- **Sandboxing:** why executing model-written code is dangerous and how containers limit blast radius.
- **LLM-as-judge:** using a model to score outputs; its limits (bias, inconsistency) and how you validated it.
- **Ablation:** removing one component to measure its contribution.
- **Hallucination in analytics:** invented numbers, wrong joins, silent row drops.
- **Correlation vs causation:** and why the critic checks for confounders.

### 9.4 Likely questions with strong answers

**Why a separate critic instead of asking the same model to double-check?**
Same prompt and same context leads to confirmation bias. The critic has a different objective (find flaws), sees the evidence fresh, and, most importantly, executes independent code. I measured the difference with config B vs C.

**What if the critic is wrong or too strict?**
Revision is capped at 3 rounds, then the system reports low confidence with the unresolved issues. I also looked at critic false alarms in the benchmark traces.

**How do you stop generated code from causing damage?**
Docker with no network, memory/CPU/PID limits, a read-only filesystem, a timeout, and only a temp working directory mounted. No secrets in the environment.

**How do you know the benchmark isn't just easy?**
Datasets include noise and trap cases with decoy correlations. I know it is synthetic, so I label it as a controlled benchmark, not a real-world claim.

**Why free models? Did quality suffer?**
Free-tier models are enough to show the architecture's value, and the LLM layer is provider-agnostic through LiteLLM. I can swap in a stronger model and re-run the benchmark.

**How would you scale this?**
Move the sandbox to a managed service, cache profiles, run checks in parallel, add database connectors, add human-in-the-loop approval for risky steps.

**What was the hardest bug / failure mode?** (prepare a real one) Examples: the executor "fixing" an error by dropping rows silently; the critic producing checks that always pass; JSON schema failures with smaller models. Describe what you saw in traces and what you changed.

### 9.5 Design decisions to mention
- Profile first, so the model sees real data facts.
- Pydantic validation at every agent boundary.
- Critic runs code rather than opining.
- Hard caps on loops, tokens and time.
- Trace store so every run is reproducible and debuggable.
- Fake LLM in tests so CI needs no API key.

### 9.6 Known limitations (put in LIMITATIONS.md)
- Synthetic benchmark; real messy data is harder.
- LLM judge for scoring can be wrong; spot-check manually.
- Single-table focus.
- Free-tier rate limits slow the benchmark.
- Statistical checks are basic, not a replacement for a statistician.

### 9.7 What I would do next
Multi-table joins, a statistics tool library (t-tests, effect sizes) the critic can call, human approval step, caching, and testing on public real datasets such as e-commerce or sales datasets from Kaggle (check their licenses).

---

## 10. Resume and portfolio

### Resume bullets
> **Skeptic Analyst: Multi-Agent Data Analysis System** | Python, LangGraph, LiteLLM, Pydantic, Docker, Streamlit
> - Built a planner-executor-critic agent loop that writes, runs and self-corrects analysis code in an isolated Docker sandbox
> - Designed an adversarial critic that generates and executes its own verification checks, improving correct conclusions from X% to Y% on a 20-dataset benchmark (use your real numbers)
> - Implemented structured outputs, trace logging, token/time budgets and CI with a fake-LLM test harness

### Portfolio checklist
- [ ] Public GitHub repo with clean README
- [ ] 2-minute demo video showing live agent steps
- [ ] Hosted demo link (demo mode)
- [ ] Results table in README
- [ ] LIMITATIONS.md and DECISIONS.md
- [ ] Architecture diagram image
- [ ] Green CI badge

### Other things worth adding
- A "trace viewer" page in Streamlit showing every LLM call.
- A short blog post or LinkedIn write-up of the benchmark findings.
- A section "What failed" in the README. Recruiters trust candidates who show failures.
