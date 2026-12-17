# Design decisions

## Profile before any model call
The planner never sees the raw CSV. It sees column names, dtypes, nulls, duplicate counts, and five sample rows computed by pandas. That is the cheapest way to stop a model from inventing a column.

## Pydantic at every agent boundary
Planner, executor, critic, and reporter each return a model. If the JSON does not match, `llm.py` sends the validation error back and retries. Agents do not scrape prose with regular expressions.

## One LLM wrapper
Every provider call goes through `src/skeptic/llm.py`, including the benchmark judge. Traces, retries, and the test double stay in one place. Cost is recorded as 0 because the default models are free-tier and their prices change.

## The critic runs code
A second prompt that says "double-check" tends to agree with the first one. The critic has to return pandas scripts. Those scripts run in the sandbox. A check that returns `passed: false` overrides an accept.

## A crashed check is inconclusive
Treating a traceback as a failed claim made the loop spend all three revisions on a critic that imported a blocked module. Crashes are stored as `passed: null`. Only a check that actually returns false forces `revise`. A critic that simply refuses to accept is still stopped by the revision cap.

## Hard caps
Three executions per step, three critic revisions, a token cap, and a wall-clock cap. After the revision cap the reporter is required to say low confidence and list the open issues. The confidence flag is set in code, not only in the prompt.

## Docker for isolation, a restricted subprocess for the demo
`docker run --network none --read-only` with memory, CPU, and pid limits is the boundary to describe in an interview. Public hosts cannot run Docker-in-Docker, and CI here does not assume Docker is installed, so `SANDBOX_MODE=local` runs a subprocess with a timeout, an import blocklist, and a path allowlist. That mode is not a security boundary. It is there so the demo and the tests still execute code.

## The path allowlist exists because a read-only container can still read `/etc`
`--read-only` stops writes. It does not stop the process from reading files in the image. The preamble refuses paths outside the work directory and the Python install. Host secrets are not mounted and are not copied into the environment.

## Tests never call a provider
`FakeLLM` returns a queue. `ScriptedLLM` returns valid plans, code, and checks so the graph, the sandbox, and the revision cap can be tested with no key. The smoke benchmark uses the same stand-in and labels every row `llm_mode=scripted`.

## Single table
Joins, Excel, and live databases are out of scope. The profile and the sandbox both assume one CSV at `/work/data.csv`.
