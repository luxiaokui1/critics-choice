"""Run the four review configurations against a real hosted LLM.

This is the experiment the original EvoAgent code only simulated: its published
numbers come from ``ControlledExperimentClient`` (a deterministic, non-LLM
stand-in). Here every arm calls the same real model with the same budget.

Usage (key is read from the environment, never from the repo):
    export GEMINI_API_KEY=...
    python scripts/run_real_llm_benchmark.py evaluation_data/pr_diff_100.jsonl \
        --model gemini-3.5-flash-lite --out output/real_llm/easy

Each arm is written to ``<out>/<arm>.json`` as soon as it finishes, so an
interrupted run can be resumed: arms whose file already exists are skipped.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evoagent.evaluation_harness import EndToEndEvaluationHarness, load_jsonl  # noqa: E402
from evoagent.evaluation_v2 import experiment_reviewer_factories  # noqa: E402
from evoagent.llm import JsonChatClient  # noqa: E402
from evoagent.course_extensions import (  # noqa: E402
    EmbeddingClient, GuidelineRetriever, LineAnchoredReviewer, RagSingleReviewer, SelfConsistencyReviewer,
    load_guideline_chunks,
)

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_ARMS = ("single-llm", "single-llm-scanner", "multi-llm-no-critic", "full-agentic")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="labelled PR-diff JSONL file")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--base-url", default=GEMINI_OPENAI_URL)
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY",
                        help="name of the environment variable holding the key")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--token-budget", type=int, default=12000)
    parser.add_argument("--time-budget", type=int, default=240,
                        help="seconds allowed per review task")
    parser.add_argument("--request-timeout", type=int, default=120,
                        help="seconds to wait for one model response")
    parser.add_argument("--embedding-key-env", default="GEMINI_API_KEY",
                        help="key for the RAG arm's embeddings (cached ones need no key)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N cases (smoke test)")
    parser.add_argument("--out", default=os.path.join(ROOT, "output", "real_llm", "run"))
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        parser.error("environment variable %s is not set" % args.api_key_env)

    client = JsonChatClient(args.base_url, api_key, args.model, provider="custom",
                            timeout=args.request_timeout)
    factories = dict(experiment_reviewer_factories(client, args.time_budget))
    # Course-extension arms (week 5/8 embeddings + RAG, week 4 temperature + voting).
    factories["single-llm-rag"] = lambda model, budget: RagSingleReviewer(
        client, GuidelineRetriever(EmbeddingClient(os.environ.get(args.embedding_key_env, "cached-only")),
                                   load_guideline_chunks()),
        budget, args.time_budget)
    factories["single-llm-vote5"] = lambda model, budget: SelfConsistencyReviewer(
        client, samples=5, temperature=0.7, total_token_budget=budget)
    # Fix for the diagnosed line-number failure: give the model the line numbers.
    factories["single-llm-anchored"] = lambda model, budget: LineAnchoredReviewer(
        client, budget, args.time_budget)
    cases = load_jsonl(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    os.makedirs(args.out, exist_ok=True)

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        path = os.path.join(args.out, arm + ".json")
        if os.path.exists(path):
            print("skip (done):", arm, flush=True)
            continue
        # Per-case progress file: Colab can reclaim the machine at any time,
        # so every finished case is appended here and skipped on restart.
        progress_path = os.path.join(args.out, arm + ".progress.jsonl")
        done = {}
        if os.path.exists(progress_path):
            with open(progress_path, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        done[row["id"]] = row
        reviewer = factories[arm](args.model, args.token_budget)
        harness = EndToEndEvaluationHarness()
        started = time.time()
        with open(progress_path, "a", encoding="utf-8") as progress:
            for case in cases:
                if case["id"] in done:
                    continue
                row = harness.run(reviewer, [case], name=arm)["case_results"][0]
                done[case["id"]] = row
                progress.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                progress.flush()
        results = [done[c["id"]] for c in cases]
        report = {
            "name": arm, "model": args.model, "dataset": os.path.basename(args.dataset),
            "wall_seconds": round(time.time() - started, 1), "case_results": results,
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
        tp = sum(r["tp"] for r in results)
        fp = sum(r["fp"] for r in results)
        fn = sum(r["fn"] for r in results)
        ok = sum(not r.get("error") for r in results)
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        print("%-22s P=%.3f R=%.3f F1=%.3f exec_ok=%d/%d" % (arm, p, r, f, ok, len(results)),
              flush=True)

if __name__ == "__main__":
    main()
