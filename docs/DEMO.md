# Live demo script (about 3 minutes)

The demo shows three things on realistic inputs: the problem with the tutorial's evidence,
the reviewer working end to end (as an MCP tool and in the web console), and how the
benchmark turns runs into numbers. Steps 2 and 5 need no API key and no network. Steps 3
and 4 call Gemini and need `GEMINI_API_KEY`; if the key or quota is not available on the
day, skip them and use the fallback noted under each step.

Outputs marked **captured** below were produced by running the command in this repository.
LLM outputs are not shown here because they vary from run to run.

## Before the presentation (not shown)

```bash
cd critics-choice
source .venv/bin/activate                 # set up as in README "Setup"
export GEMINI_API_KEY=...                 # only for steps 3 and 4

# Web console for step 4: start it now so it is warm.
export EVOAGENT_AUTH_REQUIRED=true
export EVOAGENT_AUTH_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export EVOAGENT_BOOTSTRAP_ADMIN_USERNAME=admin
export EVOAGENT_BOOTSTRAP_ADMIN_PASSWORD='<a password of at least 10 characters>'
export EVOAGENT_LLM_PROVIDER=custom
export EVOAGENT_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export EVOAGENT_LLM_API_KEY="$GEMINI_API_KEY"
export EVOAGENT_LLM_MODEL=gemini-3.5-flash-lite
python -m evoagent &                      # serves http://127.0.0.1:8080/
curl -s http://127.0.0.1:8080/health      # "status": "ok", "llm_provider": "custom"
```

Open <http://127.0.0.1:8080/> in the browser and log in once. Keep two windows ready: a
terminal at the repository root and the browser tab.

## 1. The question (0:00-0:30)

Say: EvoAgent's tutorial reports that its Lead/Workers/Critic design raises F1 from 81.4% to
92.5%. Show where that number comes from:

```bash
grep "explicitly not an LLM" evoagent/evaluation_experiments.py
```

**Captured:**

```text
    """Deterministic orchestration client; it is explicitly not an LLM."""
```

Say: the published comparison never called a model. My question: with a real model, the
same diffs and the same budget, does the Critic find more real bugs and raise fewer false
alarms than one LLM call, and what does it cost in tokens?

## 2. The reviewer as an MCP tool, no key needed (0:30-1:10)

```bash
python scripts/mcp_client_demo.py rules
```

**Captured** (takes about 1 second):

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

Point out: the client started `mcp_server.py`, did the MCP handshake, discovered three
tools and called two of them, the same steps as the MCP lecture. The demo diff
(`DEMO_DIFF` in `scripts/mcp_client_demo.py`) adds a SQL query built by string
concatenation and a hard-coded key. The pattern rules catch the key but miss the SQL
injection, because the query is assembled in a variable before `execute()`. That gap is why
an LLM reviewer is worth testing at all.

## 3. Same diff through the LLM arms (1:10-1:50, needs key)

```bash
python scripts/mcp_client_demo.py single     # one LLM call
python scripts/mcp_client_demo.py agentic    # Lead + Security + Correctness/Reliability + Critic
```

What to show: whether each mode now also reports the SQL injection (CWE-89) on line 2, and
that the agentic mode takes noticeably longer (at least 5 model calls instead of 1). The
exact wording, severities and number of findings vary between runs.

Fallback without a key: `review_diff` returns the cause instead of crashing. **Captured**
last line of `python scripts/mcp_client_demo.py single` with `GEMINI_API_KEY` unset:

```text
Review failed (RuntimeError: GEMINI_API_KEY is not set; use mode='rules' or set the key.). Try mode='rules', or retry later.
```

Say so and move on to step 5.

## 4. The web console end to end (1:50-2:30, needs key)

In the browser, on the "Submit a Pull Request Diff" page: repository `demo/api`, PR number
12, run mode `agentic · four LLM roles` (the only mode the console offers), paste the diff
below, and click "Start code review". With "Run in background queue" ticked the task is
queued and its report opens from the task list; untick it to wait for the report directly.

```diff
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1,2 @@
+password = "secret"
+eval(user_input)
```

Or from the terminal, as in the README:

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8080/v1/auth/login -H 'Content-Type: application/json' \
  -d "{\"username\":\"admin\",\"password\":\"$EVOAGENT_BOOTSTRAP_ADMIN_PASSWORD\"}" \
  | python -c 'import sys, json; print(json.load(sys.stdin)["access_token"])')
DIFF=$'diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1,2 @@\n+password = "secret"\n+eval(user_input)\n'
BODY=$(python -c 'import json, sys; print(json.dumps({"repository": "demo/api", "pull_request": 12, "diff": sys.argv[1]}))' "$DIFF")
TASK=$(curl -s -X POST http://127.0.0.1:8080/v1/reviews -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d "$BODY" | python -c 'import sys, json; print(json.load(sys.stdin)["task_id"])')
curl -s http://127.0.0.1:8080/v1/tasks/$TASK/report -H "Authorization: Bearer $TOKEN"
```

What to show in the Markdown report: the header (repository, risk, reviewer), the
**Execution facts** section (model calls, tool calls, tokens: this is the cost side of the
research question), the **LLM Agent collaboration** section (roles that actually ran:
`lead, security, correctness-reliability, critic`, and the number of Critic decisions), and
the **Findings** with file:line, severity, rule id, evidence, suggested fix and suggested
test. Expected findings for this diff: `SEC-EVAL` on `app.py:2` and
`SEC-HARDCODED-SECRET` on `app.py:1`.

Fallback without a key: every console review runs the agentic pipeline, so the console
cannot review without a model. **Captured** response of `POST /v1/reviews` with no model
configured (login, dashboard and `/health` still work):

```text
{"error": "operation failed", "detail": "agentic review requires a configured model"}
HTTP 500
```

## 5. From runs to numbers (2:30-3:00, no key needed)

```bash
python scripts/analyze_results.py output/real_llm/<model>/hard evaluation_data/pr_diff_hard_60.jsonl
```

This reads the saved benchmark runs (no API calls) and prints, per arm, strict and lenient
F1 with 95% bootstrap confidence intervals, false alarms on clean diffs, LLM calls and
tokens per case, the shuffled-label control and the paired difference against
`single-llm`. **Captured** with no LLM runs in the directory, only the always-computed
rule baseline:

```text
**pr_diff_hard_60.jsonl** (60 cases, 30 clean)

| arm | strict F1 [95% CI] | strict P / R | lenient F1 | false alarms on clean | LLM calls | tokens / case | shuffled-label F1 | ΔF1 vs single [95% CI] |
|---|---|---|---|---|---|---|---|---|
| rules-only | 0.45 [0.24, 0.63] | 0.90 / 0.30 | 0.45 | 3% | 0.0 | 0 | 0.05 | - |
```

On the easy set the same baseline scores strict F1 0.71 [0.58, 0.82]. Say: the hard set
hides the bug among realistic code and adds safe look-alikes, and rule recall drops from
0.62 to 0.30. Then show the filled-in Results table from the README (LLM arms) and end on
the answer to the research question: F1 gained, false alarms changed, and tokens spent per
case for the Critic.

## If something goes wrong

* Port 8080 busy: `EVOAGENT_PORT=8081 python -m evoagent`.
* Gemini HTTP 429 (quota): the client retries with backoff for about two minutes; if it
  still fails, switch to the fallbacks above. Do not run the full benchmark during the
  demo, it needs thousands of requests.
* Stop the console afterwards with `kill %1` (or the PID printed by `jobs -l`).
