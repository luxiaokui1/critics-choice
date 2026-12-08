"""Turn benchmark outputs into the numbers, controls and figures used in the report.

For every arm it reports, with 95% bootstrap confidence intervals over cases:
  * strict  P/R/F1 - a finding counts only if file, line (+-2) AND CWE match;
  * family  P/R/F1 - file and line must match and the CWE must be the true one,
                     a descendant of it, or a non-Pillar ancestor of it in MITRE's
                     Research View (CWE-1000); e.g. CWE-754 counts for CWE-703;
  * lenient P/R/F1 - file and line must match, any issue type is accepted
                     (compare with the "chance" row: on short diffs random
                     line guesses already score well here);
  * false-alarm rate on clean cases, mean LLM calls and tokens per case.
It also runs two validity checks that must FAIL if the evaluation is broken:
  * shuffled labels: the answer key is permuted across cases; real skill
    should collapse towards zero;
  * paired difference vs. the single-LLM baseline, resampling the same cases.

Usage: python scripts/analyze_results.py output/real_llm/easy_t0 evaluation_data/pr_diff_100.jsonl
"""
import argparse
import json
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evoagent.evaluation_harness import load_jsonl  # noqa: E402
from evoagent.finding_identity import canonical_identity  # noqa: E402

ARM_ORDER = ["chance (2 random lines)", "rules-only", "single-llm", "single-llm-anchored", "single-llm-scanner", "single-llm-rag", "single-llm-vote5",
             "multi-llm-no-critic", "full-agentic"]
LINE_TOLERANCE = 2
BOOTSTRAP = 2000
SEED = 7380


def _load_hierarchy():
    path = os.path.join(ROOT, "evaluation_data", "cwe_hierarchy_1000.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["weaknesses"]


CWE_TREE = _load_hierarchy()


def _ancestors(cwe):
    seen, todo = set(), [cwe]
    while todo:
        for parent in CWE_TREE.get(todo.pop(), {}).get("parents", []):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


def same_family(pred, truth):
    """Equal, pred more specific than truth, or pred a non-Pillar generalisation of truth."""
    if pred == truth:
        return True
    if pred not in CWE_TREE or truth not in CWE_TREE:
        return False
    if truth in _ancestors(pred):
        return True
    return pred in _ancestors(truth) and CWE_TREE[pred]["abstraction"] != "Pillar"


def _norm(path):
    path = str(path).replace("\\", "/").strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def match_counts(expected, predicted, strict):
    """Greedy one-to-one matching; returns (tp, fp, fn) for one case.

    strict: True (exact CWE), "family" (CWE hierarchy) or False (location only)."""
    used = set()
    tp = 0
    for truth in expected:
        want = canonical_identity(truth.get("rule_id", ""), truth.get("cwe", ""))
        best = None
        for j, pred in enumerate(predicted):
            if j in used or _norm(pred["path"]) != _norm(truth["path"]):
                continue
            if strict == "family":
                if not same_family(pred.get("identity"), want):
                    continue
            elif strict and pred.get("identity") != want:
                continue
            lo, hi = int(truth["start_line"]), int(truth["end_line"])
            line = int(pred.get("line") or 0)
            dist = 0 if lo <= line <= hi else min(abs(line - lo), abs(line - hi))
            if dist <= LINE_TOLERANCE and (best is None or dist < best[1]):
                best = (j, dist)
        if best is not None:
            used.add(best[0])
            tp += 1
    return tp, len(predicted) - tp, len(expected) - tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def per_case_rows(arm_report, truth_by_id, strict, truth_override=None):
    rows = []
    for case in arm_report["case_results"]:
        expected = (truth_override or truth_by_id)[case["id"]]
        predicted = case.get("predictions") or []
        if case.get("error"):
            predicted = []          # a crashed review found nothing
        rows.append(match_counts(expected, predicted, strict))
    return rows


def f1_of(rows):
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    return prf(tp, fp, fn)


def bootstrap_ci(rows, stat, rng):
    n = len(rows)
    values = sorted(stat([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(BOOTSTRAP))
    return values[int(0.025 * BOOTSTRAP)], values[int(0.975 * BOOTSTRAP) - 1]


def rules_only_report(cases):
    """Deterministic baseline with no LLM at all (the project's 14 pattern rules)."""
    from evoagent.diff_parser import parse_unified_diff
    from evoagent.review_rules import ContextRuleReviewer
    from evoagent.reviewer import LocalRuleReviewer
    # Same 14 rules (6 line rules + 8 context rules) that the "+scanner" arms add.
    reviewers = [LocalRuleReviewer(), ContextRuleReviewer()]
    results = []
    for case in cases:
        parsed = parse_unified_diff(case["diff"])
        findings = [f for r in reviewers for f in r.review(case["diff"], parsed)]
        results.append({
            "id": case["id"], "error": None, "usage": {"llm_calls": 0, "total_tokens": 0},
            "predictions": [{"identity": canonical_identity(f.rule_id, f.cwe), "path": f.path,
                             "line": f.line} for f in findings],
        })
    return {"case_results": results}


def chance_report(cases, k=2, seed=SEED):
    """Chance floor: k random added lines per diff, each labelled with a CWE drawn
    from the answer key's own CWE distribution."""
    from evoagent.diff_parser import parse_unified_diff
    rng = random.Random(seed)
    labels = [canonical_identity(t.get("rule_id", ""), t.get("cwe", ""))
              for c in cases for t in c["expected_findings"]]
    results = []
    for case in cases:
        added = parse_unified_diff(case["diff"]).added_lines
        picks = rng.sample(added, min(k, len(added)))
        results.append({"id": case["id"], "error": None, "usage": {"llm_calls": 0, "total_tokens": 0},
                        "predictions": [{"identity": rng.choice(labels), "path": a.path, "line": a.line}
                                        for a in picks]})
    return {"case_results": results}


def analyse(run_dir, dataset_path):
    cases = load_jsonl(dataset_path)
    truth = {c["id"]: c["expected_findings"] for c in cases}
    clean_ids = {c["id"] for c in cases if not c["expected_findings"]}
    arms = {"chance (2 random lines)": chance_report(cases), "rules-only": rules_only_report(cases)}
    for name in ARM_ORDER[2:]:
        path = os.path.join(run_dir, name + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                arms[name] = json.load(handle)

    rng = random.Random(SEED)
    # Shuffled answer key: same labels, assigned to the wrong cases.
    ids = [c["id"] for c in cases]
    permuted = ids[:]
    rng.shuffle(permuted)
    shuffled_truth = {a: truth[b] for a, b in zip(ids, permuted)}

    summary = {"dataset": os.path.basename(dataset_path), "cases": len(cases),
               "clean_cases": len(clean_ids), "arms": {}}
    baseline_rows = {}
    for name, report in arms.items():
        entry = {}
        for mode, strict in (("strict", True), ("family", "family"), ("lenient", False)):
            rows = per_case_rows(report, truth, strict)
            p, r, f = f1_of(rows)
            lo, hi = bootstrap_ci(rows, lambda s: f1_of(s)[2], rng)
            entry[mode] = {"precision": p, "recall": r, "f1": f, "f1_ci95": [lo, hi]}
            if mode == "strict":
                baseline_rows[name] = rows
        shuffled = per_case_rows(report, truth, True, truth_override=shuffled_truth)
        entry["shuffled_label_f1"] = f1_of(shuffled)[2]
        results = report["case_results"]
        clean = [c for c in results if c["id"] in clean_ids]
        entry["false_alarm_rate_clean"] = (
            sum(bool(c.get("predictions")) for c in clean) / len(clean) if clean else None)
        entry["errors"] = sum(bool(c.get("error")) for c in results)
        usage = [c.get("usage") or {} for c in results]
        entry["mean_llm_calls"] = statistics.mean(u.get("llm_calls") or 0 for u in usage)
        entry["mean_tokens"] = statistics.mean(u.get("total_tokens") or 0 for u in usage)
        summary["arms"][name] = entry

    # Paired bootstrap: each arm minus single-llm on the very same resampled cases.
    if "single-llm" in baseline_rows:
        base = baseline_rows["single-llm"]
        for name, rows in baseline_rows.items():
            if name == "single-llm":
                continue
            if len(rows) != len(base):
                continue
            pairs = list(zip(rows, base))
            diffs = []
            for _ in range(BOOTSTRAP):
                sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
                diffs.append(f1_of([a for a, _ in sample])[2] - f1_of([b for _, b in sample])[2])
            diffs.sort()
            summary["arms"][name]["strict_f1_minus_single_ci95"] = [
                diffs[int(0.025 * BOOTSTRAP)], diffs[int(0.975 * BOOTSTRAP) - 1]]
    return summary


def to_markdown(summary):
    head = ("| arm | strict F1 [95% CI] | strict P / R | family F1 [95% CI] | lenient F1 | false alarms on clean | "
            "LLM calls | tokens / case | shuffled-label F1 | ΔF1 vs single [95% CI] |")
    lines = ["**%s** (%d cases, %d clean)" % (summary["dataset"], summary["cases"], summary["clean_cases"]),
             "", head, "|" + "---|" * 10]
    for name in ARM_ORDER:
        e = summary["arms"].get(name)
        if not e:
            continue
        s, fam, l = e["strict"], e["family"], e["lenient"]
        delta = e.get("strict_f1_minus_single_ci95")
        lines.append("| %s | %.2f [%.2f, %.2f] | %.2f / %.2f | %.2f [%.2f, %.2f] | %.2f | %s | %.1f | %.0f | %.2f | %s |" % (
            name, s["f1"], s["f1_ci95"][0], s["f1_ci95"][1], s["precision"], s["recall"],
            fam["f1"], fam["f1_ci95"][0], fam["f1_ci95"][1], l["f1"],
            "%.0f%%" % (100 * e["false_alarm_rate_clean"]) if e["false_alarm_rate_clean"] is not None else "-",
            e["mean_llm_calls"], e["mean_tokens"], e["shuffled_label_f1"],
            "[%+.2f, %+.2f]" % tuple(delta) if delta else "-"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("dataset")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    summary = analyse(args.run_dir, args.dataset)
    print(to_markdown(summary))
    out = args.json_out or os.path.join(args.run_dir, "summary.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
