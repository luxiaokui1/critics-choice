# Critic's Choice: does a multi-agent LLM code reviewer beat standard code scanners?

CSYE 7380 final project (Northeastern University), team "Critic's Choice" (solo).

AI Code Reviewer reviews a unified `git diff` with a Lead agent, two worker agents
(Security, Correctness/Reliability) and a Critic agent that challenges every finding before
it is reported. This project measures, with real language models, whether that design pays
off. It compares the agent team with a single LLM call, a 14-rule scanner and four standard
code scanners (Bandit, Semgrep, Ruff, Pylint) on labelled PR diffs, adds a harder test set
and controls, and exposes the reviewer as an MCP server.

**Research question.** On the same labelled PR diffs, with the same model and the same
budget, does a multi-agent reviewer with a Critic find more real bugs and raise fewer false
alarms than standard scanners, a 14-rule scanner or a single LLM call, and at what token
cost?

The reviewer runs inside a [review harness](#the-review-harness) (staged workflow,
checkpoints, per-agent budgets, tool checks, finding gates and a full trace), and every
design gets the same token budget, so the comparisons change only the reviewer design.

---

## Contents

1. [What is in this repository](#what-is-in-this-repository)
2. [Setup](#setup)
3. [Quick demo (no API key)](#quick-demo-no-api-key)
4. [Models and API keys](#models-and-api-keys)
5. [Reproducing the experiments](#reproducing-the-experiments)
6. [Results](#results)
7. [Course concept map](#course-concept-map)
8. [AI Code Reviewer web console](#ai-code-reviewer-web-console)
9. [Attribution](#attribution)

---

## What is in this repository

### The review harness

The reviewer runs as a controlled program, not a free-running chat. Two layers do this:

| part | where | what it controls |
|---|---|---|
| Staged workflow | `ReviewHarness` in `evoagent/harness.py` (web console and API) | A review moves through three stages, planning (parse and check the diff), executing (the reviewers) and reviewing (rank findings, score risk, write the report), and only along allowed state transitions (`PENDING -> PLANNING -> EXECUTING -> REVIEWING -> SUCCESS`, or `FAILED` / `CANCELLED`). |
| Checkpoints and resume | `AgentRuntime` in `evoagent/runtime.py`, `TaskStore` | Each finished stage is saved as a checkpoint; a crashed or restarted review resumes from the last completed stage instead of starting over. |
| Limits and retries | `AgentRuntime` | A step limit and a wall-clock timeout per review, a fixed number of retries per stage, and cancellation at any point. |
| Per-agent budgets | `BoundedRole` in `evoagent/agentic_core.py` | The Lead, the two workers and the Critic each get their own token, time and step budget; an agent that runs out stops with `budget_exhausted` instead of looping. |
| Tool protocol | `ToolRegistry` / `AgentTool` in `evoagent/runtime.py` | Agents can call only registered tools, and every call is checked against the tool's argument schema. |
| Finding gates | `evoagent/gates.py` | Format, evidence, confidence and release checks before a finding reaches the report. |
| Trace | `TraceEvent`, the agent ledger, `evoagent/telemetry.py` | Stage changes, tool calls, Critic decisions and token counts are logged, so each review can be audited afterwards. |

Why it matters for the experiments: the benchmark (`evoagent/evaluation_v2.py`) gives every
arm the same total budget of 12,000 tokens per review; in the multi-agent arms it is split
evenly across the agent roles, and the per-agent budgets, tool checks and gates above apply.
A comparison therefore changes only the reviewer design, and the recorded token counts are
the cost column. The budget is also where the multi-agent design hit its limit: with
Qwen2.5-72B, 23-28 reviews per set used up the budget before the Lead wrote its final answer
(see [Results](#results)).

### Review configurations

| arm | what runs | LLM calls per case |
|---|---|---|
| `single-llm` | one LLM call, no rules, no Critic | 1 |
| `single-llm-scanner` | one LLM call plus the deterministic rule scanners | 1 |
| `multi-llm-no-critic` | Lead + Security + Correctness/Reliability agents, scanners, no Critic | several |
| `full-agentic` | as above plus the Critic agent | several (5 or more) |

### Scripts and modules

| file | what it does |
|---|---|
| `scripts/run_real_llm_benchmark.py` | Runs every arm against a real model through any OpenAI-compatible endpoint. Arms: `single-llm`, `single-llm-anchored`, `single-llm-scanner`, `single-llm-rag`, `single-llm-vote5`, `multi-llm-no-critic`, `full-agentic`. Writes one progress line per case, so an interrupted run (rate limit, Colab disconnect) resumes where it stopped. |
| `evoagent/course_extensions.py` | Three new arms. `single-llm-anchored`: the prompt also lists every added line with its path and new-file line number (added after diagnosing that the model miscounts hunk offsets). `single-llm-rag`: the `skills/*/SKILL.md` review checklists are split into sections, embedded (`gemini-embedding-001`, cached on disk), and the most similar sections are retrieved into the single reviewer's prompt. `single-llm-vote5`: self-consistency, the single reviewer is sampled 5 times at temperature 0.7 and a finding is kept only if a majority report it. |
| `scripts/make_hard_set.py` | Generates `evaluation_data/pr_diff_hard_60.jsonl`: 60 harder cases (30 with one bug, 30 clean) using the same 21 bug types, hidden among 15-30 benign added lines in a realistic module. Clean cases contain a safe look-alike (parameterised SQL, secret read from the environment, ...) that tempts false alarms. Deterministic (seed 7380). |
| `scripts/analyze_results.py` | Strict matching (file, line within 2, and CWE must match), CWE-family matching (MITRE CWE-1000 hierarchy, `evaluation_data/cwe_hierarchy_1000.json`) and lenient matching (file and line only), a chance floor (random added lines), 95% bootstrap confidence intervals over cases, paired bootstrap of each arm minus `single-llm`, false-alarm rate on clean cases, tokens per case, a `rules-only` baseline, and a shuffled-label control that must drop to about zero if the scoring is sound. |
| `scripts/run_tool_baselines.py` | Runs four standard code scanners as baselines: Bandit, Semgrep (default and broad rule packs), Ruff and Pylint. Each scans the post-change files; only findings on added lines are kept, and they are scored with the same functions as the LLM arms (family F1 for the tools that report a CWE, location-only F1 for all four), with the paired difference full-agentic minus tool. Writes `output/tool_baselines/`. Tool versions are pinned in `requirements-baselines.txt`. |
| `scripts/make_figures.py` | Draws the result figures from the `summary.json` files. |
| `scripts/train_triage_mlp.py` | A small PyTorch MLP (Linear/ReLU layers, `BCEWithLogitsLoss`, Adam) on embeddings of the added lines, asking whether a cheap model can decide which diffs deserve the expensive multi-agent review. Trained on the easy set, tested on the hard set, with a logistic-regression baseline, a shuffled-label control and grouped 5-fold cross-validation. |
| `mcp_server.py` | MCP server exposing three tools: `review_diff(diff, mode)` with modes `rules` (no LLM), `single` and `agentic`; `list_review_skills()`; `read_review_skill(name)`. Follows the course MCP lecture pattern (`from mcp.server.mcpserver import MCPServer`, `@mcp.tool()`). |
| `scripts/mcp_client_demo.py` | MCP client that starts the server over stdio, performs the handshake, lists the tools and calls them on a demo diff. |
| `colab/setup_and_run.sh` | Serves an open model with vLLM on a Colab GPU (default `Qwen/Qwen2.5-14B-Instruct-AWQ`) and launches every arm on both datasets against it. |
| `requirements-experiments.txt` | Pinned extra dependencies for the files above. |

Changes to the original code (all marked with comments in the source):

* `evoagent/llm.py`: retries HTTP 429/5xx and network errors with exponential backoff,
  building a fresh `urllib.request.Request` on each attempt (re-sending the same object
  makes Google's front end answer HTTP 400); accepts a bare JSON array of findings as
  `{"findings": [...]}`; sampling temperature is configurable (default 0).
* `evoagent/agentic_core.py`: a malformed agent action is fed back to the model once as an
  error observation instead of failing the whole review.
* `evoagent/evaluation_harness.py`: each case result also records the predictions and the
  token/call usage, so the analysis can rescore and cost every case.

### Layout

```text
evoagent/              reviewer, agents, web console, evaluation code (agent runtime + changes above)
evoagent/course_extensions.py   RAG and self-consistency arms (new)
mcp_server.py          MCP server (new)
scripts/               benchmark, analysis, tool baselines, MLP, hard-set generator (new) + original experiment scripts
colab/                 vLLM serving + benchmark launcher for Colab (new)
evaluation_data/       pr_diff_100.jsonl (easy set), pr_diff_hard_60.jsonl (generated here)
skills/                9 review checklists (SKILL.md) used by the agents and by the RAG arm
web/                   web console front end
tests/                 unit tests
output/                benchmark outputs, tool-baseline results, embedding cache, MLP results
docs/DEMO.md           3-minute live-demo script
```

---

## Setup

Requires Python 3.11 (tested with 3.11.15 on Linux).

```bash
git clone <this-repository> critics-choice
cd critics-choice
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt               # web console and reviewer only
python -m pip install -r requirements-experiments.txt   # + MCP, numpy, scikit-learn, torch (CPU), matplotlib
```

`requirements.txt` holds the original runtime dependencies with pinned versions.
`requirements-experiments.txt` includes it and adds `mcp`, `numpy`, `scikit-learn`,
`torch` and `matplotlib`; it uses the PyTorch CPU wheel index so no CUDA build is
downloaded. PostgreSQL and Redis are optional: without `EVOAGENT_DATABASE_URL` and
`EVOAGENT_REDIS_URL` the system uses SQLite and an in-process queue.

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

---

## Quick demo (no API key)

The MCP client starts the MCP server, lists its tools and reviews a small diff that adds a
SQL query built by string concatenation and a hard-coded API key, using the rule-only mode:

```bash
python scripts/mcp_client_demo.py rules
```

Expected output:

```text
tool: review_diff
tool: list_review_skills
tool: read_review_skill

api-compatibility — Review public API, CLI, configuration, event, and schema changes for backward-compatibility breaks. Use when a change modifies request or response fields, defaults, endpoints, command options, serialized data, or integration contracts. ...

1 issue(s) found (mode=rules):

1. [high] Possible hardcoded credential — app/db.py:3
   CWE: CWE-798
   evidence: api_key = "sk-live-1234567890"
   fix: Read it from a secrets manager or an environment variable, and rotate the committed credential immediately.
```

The pattern rules catch the secret but miss the SQL injection, because the query is built
in a variable before it reaches `execute()`. With a key set,
`python scripts/mcp_client_demo.py single` and `... agentic` run the same diff through one
LLM call and through the full Lead/Workers/Critic pipeline. See `docs/DEMO.md` for the
presentation walkthrough.

To use the server from any MCP client, register the command
`python /absolute/path/to/mcp_server.py` (stdio transport) and pass `GEMINI_API_KEY` in
its environment.

---

## Models and API keys

Keys are read only from environment variables and are never stored in the repository
(`.env` is git-ignored).

**Gemini (hosted).** Google's OpenAI-compatible endpoint
`https://generativelanguage.googleapis.com/v1beta/openai`, default model
`gemini-3.5-flash-lite`, key in `GEMINI_API_KEY`. The same key is used for
`gemini-embedding-001` embeddings (RAG arm and MLP). The free tier allows 500 requests per
day for `gemini-3.5-flash-lite`, which is not enough for the full benchmark: the six arms
together need about 17 or more chat requests per case (1 + 1 + 1 + 5 + several + several),
i.e. thousands of requests for the 160 cases. Runs resume from their progress files, so a
run can be continued after the quota resets, or a paid key can be used.

```bash
export GEMINI_API_KEY=...        # never commit it
```

**Open models (vLLM).** Any model served by vLLM's OpenAI-compatible server works through
`--base-url` and `--api-key-env`. `colab/setup_and_run.sh` serves
`Qwen/Qwen2.5-14B-Instruct-AWQ` on a Colab GPU (see below).

`mcp_server.py` uses Gemini; `CRITICS_CHOICE_MODEL` overrides the model name.

---

## Reproducing the experiments

All commands run from the repository root with the virtual environment active.

**1. Hard test set** (already committed; regenerating gives a byte-identical file):

```bash
python scripts/make_hard_set.py --out evaluation_data/pr_diff_hard_60.jsonl
```

**2a. Benchmark with Gemini** (one directory per model and dataset):

```bash
ARMS=single-llm,single-llm-anchored,single-llm-scanner,single-llm-rag,single-llm-vote5,multi-llm-no-critic,full-agentic
python scripts/run_real_llm_benchmark.py evaluation_data/pr_diff_100.jsonl \
    --model gemini-3.5-flash-lite --arms $ARMS --out output/real_llm/gemini-3.5-flash-lite/easy
python scripts/run_real_llm_benchmark.py evaluation_data/pr_diff_hard_60.jsonl \
    --model gemini-3.5-flash-lite --arms $ARMS --out output/real_llm/gemini-3.5-flash-lite/hard
```

Add `--limit 3` for a smoke test. Each finished arm is written to `<out>/<arm>.json`;
unfinished arms continue from `<out>/<arm>.progress.jsonl` when the command is repeated.
Without `--arms` only the four original arms run.

**2b. Benchmark with an open model on Colab (vLLM).** In a Colab notebook with a GPU
runtime (A100 or L4), put this repository at `/content/cc` (clone or upload) and run:

```bash
cd /content/cc
bash colab/setup_and_run.sh          # installs vLLM, downloads the model, starts the server on :8000,
                                     # launches all 7 arms x 2 datasets in the background
tail -f logs/easy_full-agentic.log   # progress; one log per dataset and arm
```

`MODEL=<hf-repo> NAME=<served-name> bash colab/setup_and_run.sh` serves a different model.
Results are written to `output/real_llm/<NAME>/{easy,hard}/`; copy that folder back to run
the analysis. The script is safe to re-run after a disconnect: it reuses the downloaded
model and running jobs, and the benchmark resumes per case. The RAG arm needs the embedding
cache `output/embedding_cache.json` (or `GEMINI_API_KEY` set on the VM to compute missing
embeddings).

The same runner works against any local vLLM server:

```bash
export LOCAL_KEY=local-vllm
python scripts/run_real_llm_benchmark.py evaluation_data/pr_diff_100.jsonl \
    --model qwen2.5-14b-instruct-awq --base-url http://127.0.0.1:8000/v1 --api-key-env LOCAL_KEY \
    --time-budget 1800 --request-timeout 600 --arms $ARMS --out output/real_llm/qwen2.5-14b-instruct-awq/easy
```

**3. Analysis** (no API calls; prints a Markdown table and writes `summary.json` into the
run directory):

```bash
python scripts/analyze_results.py output/real_llm/gemini-3.5-flash-lite/easy evaluation_data/pr_diff_100.jsonl
python scripts/analyze_results.py output/real_llm/gemini-3.5-flash-lite/hard evaluation_data/pr_diff_hard_60.jsonl
```

The `rules-only` row is always computed, so the command also works on an empty directory.

Figures (`fig_f1_<n>.png` per model, `fig_cost.png` for all models):

```bash
F=output/real_llm/final
python scripts/make_figures.py $F/figs "Qwen2.5-14B:$F/qwen2.5-14b/easy/summary.json:$F/qwen2.5-14b/hard/summary.json" \
    "Qwen2.5-72B:$F/qwen2.5-72b/easy/summary.json:$F/qwen2.5-72b/hard/summary.json"
```

**4. Triage MLP** (uses `output/embedding_cache.json`; with the cache present it runs
offline in under a minute on a CPU, otherwise it needs `GEMINI_API_KEY`):

```bash
python scripts/train_triage_mlp.py      # prints a table, writes output/triage_mlp.json
```

**5. Standard scanners as baselines** (no API calls; Semgrep downloads its rule packs, so it
needs network access; takes a few minutes):

```bash
python -m pip install -r requirements-baselines.txt     # bandit, semgrep, ruff, pylint
python scripts/run_tool_baselines.py                     # writes output/tool_baselines/RESULTS.md and summary.json
```

**6. The original simulated experiments**, for comparison. This uses
`ControlledExperimentClient`, not a model:

```bash
python scripts/run_controlled_experiments.py --output output/controlled_experiments.json
```


---

## Results


Final runs (December 2026): Qwen2.5-14B-Instruct-AWQ (vLLM, Colab L4) and Qwen2.5-72B-Instruct-AWQ
(vLLM, Colab RTX PRO 6000), temperature 0, 12,000 tokens per review. Raw per-case outputs, summaries
and figures are in `output/real_llm/final/`; `RESULTS.md` there has every metric, `PAIRED_DELTAS.md`
the paired comparisons and `COMPLETED_ONLY.md` the check on reviews that every arm completed.

**Main metric: family F1.** A finding counts if it is in the right file, within 2 lines, and its CWE is
the true one, more specific, or a non-Pillar parent in MITRE CWE-1000. Strict (exact CWE) and lenient
(location only) are also reported. Lenient is not used as the main metric: on the easy set a diff
adds 1.4 lines on average, so two random lines already score lenient F1 0.45.

| arm | 14B easy | 14B hard | 72B easy | 72B hard | tokens/review, hard (14B / 72B) |
|---|---|---|---|---|---|
| chance floor (2 random added lines) | 0.09 [0.04, 0.15] | 0.07 [0.01, 0.12] | 0.09 [0.04, 0.15] | 0.07 [0.01, 0.12] | 0 / 0 |
| rules-only (14 rules, no LLM) | 0.82 [0.72, 0.91] | 0.73 [0.57, 0.86] | 0.82 [0.72, 0.91] | 0.73 [0.57, 0.86] | 0 / 0 |
| `single-llm` | 0.17 [0.07, 0.27] | 0.03 [0.00, 0.10] | 0.30 [0.20, 0.40] | 0.11 [0.03, 0.22] | 1,259 / 1,345 |
| `single-llm-anchored` | 0.24 [0.14, 0.34] | 0.11 [0.04, 0.18] | 0.29 [0.21, 0.37] | 0.20 [0.12, 0.29] | 1,809 / 1,877 |
| `single-llm-scanner` | 0.50 [0.41, 0.58] | 0.45 [0.31, 0.58] | 0.38 [0.30, 0.45] | 0.43 [0.31, 0.55] | 1,262 / 1,352 |
| `single-llm-rag` | 0.30 [0.19, 0.42] | 0.00 [0.00, 0.00] | 0.31 [0.22, 0.40] | 0.09 [0.02, 0.17] | 1,891 / 2,022 |
| `single-llm-vote5` | 0.18 [0.07, 0.30] | 0.00 [0.00, 0.00] | 0.35 [0.25, 0.45] | 0.05 [0.00, 0.16] | 6,218 / 6,720 |
| `multi-llm-no-critic` | 0.46 [0.36, 0.58] | 0.33 [0.20, 0.48] | 0.41 [0.31, 0.52] | 0.41 [0.24, 0.58] | 16,605 / 10,887 |
| `full-agentic` | 0.49 [0.38, 0.60] | 0.35 [0.22, 0.49] | 0.41 [0.30, 0.52] | 0.37 [0.21, 0.52] | 17,679 / 12,605 |

Paired bootstrap, family F1 (95% CI): full-agentic minus rules-only is -0.33 [-0.43, -0.23] and
-0.39 [-0.47, -0.28] with 14B, -0.41 [-0.52, -0.31] and -0.37 [-0.50, -0.22] with 72B (easy, hard).
The Critic (full-agentic minus multi-llm-no-critic) is never significant: +0.03, +0.02, +0.00, -0.04,
every CI includes 0. The shuffled-label control stays at or below 0.04 for every arm.

**Standard scanners** (`scripts/run_tool_baselines.py`, full tables in
`output/tool_baselines/RESULTS.md`). Bandit 1.9.4 and Semgrep 1.157 report CWEs, so they are
scored with family F1 like the LLM arms:

| design | easy | hard | clean flagged, hard |
|---|---|---|---|
| Bandit (all severities) | 0.37 [0.21, 0.52] | 0.44 [0.24, 0.61] | 7% |
| Semgrep (`p/python` + `p/security-audit`) | 0.38 [0.21, 0.54] | 0.49 [0.31, 0.64] | 3% |
| Semgrep, broad rule packs | 0.47 [0.30, 0.62] | 0.46 [0.29, 0.61] | 13% |
| full-agentic, 14B / 72B | 0.49 / 0.41 | 0.35 / 0.37 | 67% / 17% |

Full-agentic minus Bandit is +0.12, +0.04 (easy) and -0.09, -0.07 (hard) for 14B / 72B;
minus Semgrep +0.11, +0.03 and -0.14, -0.12. All 8 paired CIs include 0, so the agent team
ties both tools while spending 12,000-18,000 tokens per review. Both tools check security
only and miss every reliability bug type (`REL-*`).

Ruff 0.17.7 (`S,B,BLE,E722,T20,DTZ,ASYNC`) and Pylint 4.2 report their own rule codes, not
CWEs, so all four tools are also compared on location only (same file, line within 2).
There Ruff scores 0.66 / 0.76 (easy / hard) and beats full-agentic in three of four
comparisons (72B easy -0.22 [-0.37, -0.06]; hard -0.38 [-0.53, -0.22] with 14B and
-0.30 [-0.47, -0.13] with 72B); Bandit also beats it on the hard set (-0.29 and -0.22).
Pylint flags every clean case (on the hard set 199 of its 209 hits on added lines are
`unused-variable`, an artefact of the synthetic code), so its row is not meaningful.
The 14-rule scanner scores above every tool, but the test sets were built from the same 21
bug types it checks, which favours it.

Why one LLM call scores low: given only the diff it gets line numbers wrong (on 8 hard buggy diffs,
15 of 17 findings named an unchanged line and were discarded). With the line numbers supplied
(`single-llm-anchored`) lenient recall on the hard set rises from 0.13 to 0.90 (14B), but the model
then flags 97-100% of clean diffs and often names the wrong CWE. The multi-agent arms score above a
single call mainly because their workers call the 14 rules as a tool, while the LLM adds false alarms
(73% / 67% of clean diffs flagged with 14B, against 8% / 3% for the rules alone).

Caveat: 72B multi-agent reviews ran out of the shared token budget mid-answer in 23-28 cases per set
(scored as no findings). On the reviews every arm completed, rules-only still scores 0.90 / 0.76 and
full-agentic 0.45 / 0.44.

Triage MLP (`scripts/train_triage_mlp.py`, 5 seeds): trained on the easy set, tested on the hard
set, accuracy 0.50 (it flags nothing); shuffled labels 0.51; grouped 5-fold CV AUROC 0.95 inside the
easy set and 0.27 inside the hard set.

Gemini 3.5 Flash-Lite (free tier, one arm before the daily quota ran out): single-llm on the easy
set, strict F1 0.40.

---

## Course concept map

| course topic (week) | where it appears in the code |
|---|---|
| Prompting, ReAct-style reason-act loops (week 1) | Role prompts `LEAD_PROMPT`, `SECURITY_PROMPT`, `RELIABILITY_PROMPT`, `CRITIC_PROMPT` and the bounded tool-or-final action loop `BoundedRole` in `evoagent/agentic_core.py`; single-reviewer prompt `SINGLE_REVIEW_PROMPT` in `evoagent/evaluation_v2.py`; JSON-only output parsing in `evoagent/llm.py` |
| Artificial neural networks (weeks 2-3) | `scripts/train_triage_mlp.py`: `nn.Sequential` of Linear/ReLU layers, `BCEWithLogitsLoss`, Adam, compared with logistic regression |
| Temperature and sampling (week 4) | `temperature` in `evoagent/llm.py` (0 for repeatable answers); `SelfConsistencyReviewer` in `evoagent/course_extensions.py` (5 samples at 0.7, majority vote) |
| Embeddings and similarity (week 5) | `EmbeddingClient`, `cosine`, `GuidelineRetriever` in `evoagent/course_extensions.py`; embeddings as MLP features in `scripts/train_triage_mlp.py` |
| Agents and tools (week 6) | Lead/Workers/Critic in `evoagent/agentic_core.py`; `ToolRegistry`/`AgentTool` with argument-schema checks in `evoagent/runtime.py`; repository tools (`search_diff`, `read_file`, ...) in `evoagent/repository_tools.py`; output gates in `evoagent/gates.py` |
| Retrieval-augmented generation (week 8) | `RagSingleReviewer` and `load_guideline_chunks` in `evoagent/course_extensions.py` (checklist sections retrieved into the prompt) |
| Model Context Protocol (MCP lecture) | `mcp_server.py` (three `@mcp.tool()` functions), `scripts/mcp_client_demo.py` (stdio client: handshake, list tools, call tool) |
| Transformers, attention, tokens (weeks 4, 5, 7) | Discussed only, not implemented: the reviewers call hosted or vLLM-served transformer models; token budgets and per-case token counts are tracked (`evoagent/context_manager.py`, `evoagent/telemetry.py`) and reported as cost |

---

## AI Code Reviewer web console

The reviewer also has a web console and a JSON API (the essentials for bash are below). Every review in the console runs the
agentic pipeline, so **a model must be configured**: without one, `POST /v1/reviews`
returns HTTP 500 with `"detail": "agentic review requires a configured model"`, while login,
the dashboard, the skills list and `/health` still work.

Start the console with a local admin and Gemini as the model:

```bash
export EVOAGENT_AUTH_REQUIRED=true
export EVOAGENT_AUTH_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"  # >= 32 bytes
export EVOAGENT_BOOTSTRAP_ADMIN_USERNAME=admin
export EVOAGENT_BOOTSTRAP_ADMIN_PASSWORD='<choose a password of at least 10 characters>'
export EVOAGENT_LLM_PROVIDER=custom
export EVOAGENT_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export EVOAGENT_LLM_API_KEY="$GEMINI_API_KEY"
export EVOAGENT_LLM_MODEL=gemini-3.5-flash-lite
python -m evoagent
```

Then open <http://127.0.0.1:8080/> and log in. The bootstrap admin is created only if the
user name does not exist yet; settings are read at start-up, so restart after changing
them. A `.env` file in the project root is also read (real environment variables take
precedence); `.env.example` lists every setting. Other providers: `EVOAGENT_LLM_PROVIDER`
= `deepseek` (with `EVOAGENT_DEEPSEEK_API_KEY`), `openrouter-deepseek-free` or
`openrouter-free` (with `EVOAGENT_OPENROUTER_API_KEY`), or `custom` for any
OpenAI-compatible endpoint (e.g. a vLLM server).

The same through the API:

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8080/v1/auth/login -H 'Content-Type: application/json' \
  -d "{\"username\":\"admin\",\"password\":\"$EVOAGENT_BOOTSTRAP_ADMIN_PASSWORD\"}" \
  | python -c 'import sys, json; print(json.load(sys.stdin)["access_token"])')

DIFF=$'diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1,2 @@\n+password = "secret"\n+eval(user_input)\n'
BODY=$(python -c 'import json, sys; print(json.dumps({"repository": "demo/api", "pull_request": 12, "diff": sys.argv[1]}))' "$DIFF")

curl -s -X POST http://127.0.0.1:8080/v1/reviews -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d "$BODY"            # returns {"task_id": ..., "state": ..., "report": ...}
curl -s http://127.0.0.1:8080/v1/tasks/<task-id>/report -H "Authorization: Bearer $TOKEN"   # Markdown report
```

Main endpoints:

| method | path | purpose |
|---|---|---|
| `GET` | `/health` | health check, configured provider and model |
| `POST` | `/v1/auth/login` | log in, returns a short-lived Bearer token |
| `POST` | `/v1/reviews` (`?async=true` for asynchronous) | create a review task from a diff |
| `GET` | `/v1/tasks/{id}` | task state, trace and report |
| `GET` | `/v1/tasks/{id}/report` | Markdown report |
| `POST` | `/v1/tasks/{id}/feedback` | report a false positive, missed bug or bad fix |
| `GET` | `/api/dashboard`, `/api/tasks`, `/api/skills` | console data |
| `POST` | `/webhooks/github` | GitHub `pull_request` webhook (HMAC-SHA256 signed with `EVOAGENT_GITHUB_WEBHOOK_SECRET`) |
| `GET` | `/metrics` | Prometheus metrics |

The runtime also supports GitHub webhooks and PR comments, prompt/skill evolution with
evaluation gates, PostgreSQL/Redis (`docker compose up`), and automatic fix branches; these
were not changed and were not used in the experiments.

Architecture of one agentic review:

```text
HTTP API / GitHub webhook
        |
        v
ReviewService -- TaskStore (SQLite or PostgreSQL)
        |
        v
ReviewHarness (runtime, checkpoints, budgets, trace)
        |-- DiffParser and deterministic rule scanners
        `-- Agentic Lead/Workers
              |-- Lead: assigns work, judges risk, may request one revision, writes final synthesis
              |-- Security worker: untrusted input, authorisation, secrets, dangerous calls
              |-- Correctness/Reliability worker: state, exceptions, concurrency, resources
              |-- Critic: blind review of every candidate finding, objections and evidence checks
              `-- Gates: format, evidence, confidence and release checks
```

---

## Attribution

* **EvoAgent PR reviewer** (all code in the first commit, including `evoagent/`, `web/`,
  `skills/`, `tests/`, the original `scripts/`, Docker files and
  `evaluation_data/pr_diff_100.jsonl`): third-party tutorial code from the Feishu tutorial
  "EvoAgent：自进化Harness智能体" ("EvoAgent: a self-evolving harness agent") by
  诺夫斯基雪糕, 小马, 用户601790 and 高日祥. Used for study purposes; the modifications made
  here are listed in [What this project adds](#what-this-project-adds).
* **MCP server pattern**: `mcp_server.py` and `scripts/mcp_client_demo.py` follow the
  CSYE 7380 MCP lecture example (`MCPServer`, `@mcp.tool()`, stdio client session).
* **Triage MLP recipe**: follows the course's `ann_can_diag` notebook (Linear/ReLU stack,
  `BCEWithLogitsLoss`, Adam).
* **Models**: Gemini models via Google's API; `Qwen/Qwen2.5-14B-Instruct-AWQ` from Hugging
  Face, served with vLLM.
* **Libraries**: see `requirements.txt` and `requirements-experiments.txt`.

**Use of AI tools.** Claude Code (Anthropic) was used to assist with code development and figure generation.
