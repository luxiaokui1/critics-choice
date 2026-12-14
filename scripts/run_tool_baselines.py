"""Standard code scanners as baselines: Bandit, Semgrep, Ruff and Pylint.

Each tool scans the post-change files of every case (``after_files``). A finding is kept
only if it is on a line the diff added, so the tools are judged on the same lines as the
LLM reviewers. Findings are then scored with the same functions as
``scripts/analyze_results.py``.

Two comparisons are reported:

* Family F1 (main metric) for the tools that report a CWE: Bandit and Semgrep.
* Location-only F1 (same file, line within 2, any type) for all four tools, because Ruff
  and Pylint report their own rule codes and no CWE.

Each table also gives the share of clean cases flagged and the paired bootstrap difference
``full-agentic minus tool`` for the Qwen2.5-14B and -72B runs in ``output/real_llm/final``.

Usage (tools from ``requirements-baselines.txt`` on PATH; Semgrep downloads its rule packs,
so it needs network access):

    python scripts/run_tool_baselines.py              # writes output/tool_baselines/
    python scripts/run_tool_baselines.py --bin-dir /path/to/venv/bin
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import analyze_results as A  # noqa: E402
from evoagent.diff_parser import parse_unified_diff  # noqa: E402
from evoagent.finding_identity import canonical_identity  # noqa: E402

DATASETS = [("easy", "evaluation_data/pr_diff_100.jsonl"), ("hard", "evaluation_data/pr_diff_hard_60.jsonl")]
MODELS = ["qwen2.5-14b", "qwen2.5-72b"]
FINAL = os.path.join(ROOT, "output", "real_llm", "final")

# Semgrep rule packs. "default" is the configuration used in the main comparison;
# "broad" adds correctness and best-practice packs to check that a larger rule set
# does not change the conclusion.
SEMGREP_CONFIGS = {
    "semgrep": ["p/python", "p/security-audit"],
    "semgrep-broad": ["p/default", "p/python", "p/security-audit", "p/ci",
                      "r/python.lang.correctness", "r/python.lang.best-practice"],
}
# Ruff rule groups that cover security and reliability problems (bandit port, bugbear,
# blind except, bare except, print, naive datetime, async).
RUFF_SELECT = "S,B,BLE,E722,T20,DTZ,ASYNC"
# Pylint without convention/refactor messages; imports of project modules cannot resolve
# in a single-file checkout.
PYLINT_ARGS = ["--disable=C,R,import-error", "--score=n", "--output-format=json"]

N_BOOT = 2000


def added_lines(case):
    return {(A._norm(a.path), a.line) for a in parse_unified_diff(case["diff"]).added_lines}


def write_files(case, root):
    paths = []
    for path, text in case["after_files"].items():
        full = os.path.join(root, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(text)
        paths.append(path)
    return paths


def cwe_identity(cwe_number, fallback):
    return canonical_identity("", "CWE-%s" % cwe_number) if cwe_number else "RULE:" + fallback


def report(cases, scan_one):
    """Run ``scan_one(case, tmpdir) -> list of predictions`` and keep added lines only."""
    out = []
    for case in cases:
        keep = added_lines(case)
        with tempfile.TemporaryDirectory() as d:
            write_files(case, d)
            preds = scan_one(case, d)
        preds = [p for p in preds if (p["path"], p["line"]) in keep]
        out.append({"id": case["id"], "error": None, "predictions": preds})
    return {"case_results": out}


def bandit_scan(exe):
    def scan(case, d):
        r = subprocess.run([exe, "-r", d, "-f", "json", "-q"], capture_output=True, text=True)
        preds = []
        for x in json.loads(r.stdout)["results"]:
            preds.append({
                "identity": cwe_identity(x.get("issue_cwe", {}).get("id"), x["test_id"]),
                "path": os.path.relpath(x["filename"], d).replace("\\", "/"),
                "line": x["line_number"],
                "test": x["test_id"],
            })
        return preds
    return scan


def ruff_scan(exe):
    def scan(case, d):
        r = subprocess.run([exe, "check", "--isolated", "--select", RUFF_SELECT, "--output-format", "json",
                            "--exit-zero", "."], capture_output=True, text=True, cwd=d)
        return [{"identity": "RULE:" + x["code"],
                 "path": os.path.relpath(x["filename"], d).replace("\\", "/"),
                 "line": x["location"]["row"], "test": x["code"]} for x in json.loads(r.stdout)]
    return scan


def pylint_scan(exe):
    def scan(case, d):
        files = list(case["after_files"])
        r = subprocess.run([exe] + PYLINT_ARGS + files, capture_output=True, text=True, cwd=d)
        return [{"identity": "RULE:" + x["message-id"], "path": x["path"].replace("\\", "/"),
                 "line": x["line"], "test": x["symbol"]} for x in json.loads(r.stdout or "[]")]
    return scan


def semgrep_report(exe, cases, configs):
    """Semgrep is slow to start, so all cases are scanned in one call (one folder per case)."""
    by_case = {}
    with tempfile.TemporaryDirectory() as d:
        files = []
        for case in cases:
            files += [os.path.join(case["id"], p) for p in write_files(case, os.path.join(d, case["id"]))]
        cmd = [exe, "--metrics=off", "--json", "-q"]
        for c in configs:
            cmd += ["--config", c]
        r = subprocess.run(cmd + files, capture_output=True, text=True, cwd=d)
        result = json.loads(r.stdout)
        scanned = len(result["paths"]["scanned"])
        if scanned != len(files):
            raise SystemExit("semgrep scanned %d of %d files" % (scanned, len(files)))
        for x in result["results"]:
            rel = os.path.relpath(x["path"] if os.path.isabs(x["path"]) else os.path.join(d, x["path"]), d)
            case_id, path = rel.split(os.sep)[0], "/".join(rel.split(os.sep)[1:])
            cwes = x["extra"]["metadata"].get("cwe") or []
            cwes = [cwes] if isinstance(cwes, str) else cwes
            m = re.match(r"CWE-(\d+)", cwes[0]) if cwes else None
            by_case.setdefault(case_id, []).append({
                "identity": cwe_identity(m.group(1) if m else None, x["check_id"]),
                "path": path, "line": x["start"]["line"], "test": x["check_id"].split(".")[-1],
            })
    out = []
    for case in cases:
        keep = added_lines(case)
        preds = [p for p in by_case.get(case["id"], []) if (p["path"], p["line"]) in keep]
        out.append({"id": case["id"], "error": None, "predictions": preds})
    return {"case_results": out}


def paired_delta(a, b):
    rng = random.Random(A.SEED)
    n = len(a)
    diffs = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(A.f1_of([a[i] for i in idx])[2] - A.f1_of([b[i] for i in idx])[2])
    diffs.sort()
    return A.f1_of(a)[2] - A.f1_of(b)[2], diffs[int(0.025 * N_BOOT)], diffs[int(0.975 * N_BOOT) - 1]


def score_row(rep, truth, clean, mode):
    rows = A.per_case_rows(rep, truth, mode)
    p, r, f = A.f1_of(rows)
    lo, hi = A.bootstrap_ci(rows, lambda rs: A.f1_of(rs)[2], random.Random(A.SEED))
    by_id = {x["id"]: x for x in rep["case_results"]}
    flagged = sum(1 for i in clean if by_id[i].get("predictions")) / len(clean)
    return rows, {"precision": p, "recall": r, "f1": f, "ci": [lo, hi], "clean_flagged": flagged}


def find_exe(name, bin_dir):
    exe = os.path.join(bin_dir, name) if bin_dir else shutil.which(name)
    if not exe or not os.path.exists(exe):
        raise SystemExit("%s not found; pip install -r requirements-baselines.txt" % name)
    return exe


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin-dir", help="folder holding the bandit/semgrep/ruff/pylint executables")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "tool_baselines"))
    args = ap.parse_args()
    exe = {n: find_exe(n, args.bin_dir) for n in ["bandit", "semgrep", "ruff", "pylint"]}
    os.makedirs(args.out, exist_ok=True)

    summary, lines = {}, ["# Standard scanners as baselines", "",
                          "Generated by `scripts/run_tool_baselines.py`. F1 with 95% bootstrap CI; "
                          "paired differences are full-agentic minus the tool.", ""]
    for tag, path in DATASETS:
        cases = A.load_jsonl(os.path.join(ROOT, path))
        truth = {c["id"]: c["expected_findings"] for c in cases}
        clean = [c["id"] for c in cases if not c["expected_findings"]]
        print("==", tag, flush=True)
        tools = {
            "bandit": report(cases, bandit_scan(exe["bandit"])),
            "semgrep": semgrep_report(exe["semgrep"], cases, SEMGREP_CONFIGS["semgrep"]),
            "semgrep-broad": semgrep_report(exe["semgrep"], cases, SEMGREP_CONFIGS["semgrep-broad"]),
            "ruff": report(cases, ruff_scan(exe["ruff"])),
            "pylint": report(cases, pylint_scan(exe["pylint"])),
        }
        for name, rep in tools.items():
            with open(os.path.join(args.out, "%s_%s.json" % (name, tag)), "w") as fh:
                json.dump(rep, fh, indent=1)
        refs = {"chance": A.chance_report(cases), "rules-only": A.rules_only_report(cases)}
        agents = {}
        for m in MODELS:
            with open(os.path.join(FINAL, m, tag, "full-agentic.json")) as fh:
                agents["full-agentic " + m] = json.load(fh)

        summary[tag] = {}
        for mode, label, names in [("family", "family F1", ["bandit", "semgrep", "semgrep-broad"]),
                                   (False, "location-only F1", ["bandit", "semgrep", "semgrep-broad", "ruff", "pylint"])]:
            key = "family" if mode == "family" else "location"
            table, rows = {}, {}
            for name, rep in list(refs.items()) + [(n, tools[n]) for n in names] + list(agents.items()):
                rows[name], table[name] = score_row(rep, truth, clean, mode)
            deltas = {}
            for m in MODELS:
                for n in names:
                    d, lo, hi = paired_delta(rows["full-agentic " + m], rows[n])
                    deltas["%s - %s" % (m, n)] = [d, lo, hi]
            summary[tag][key] = {"scores": table, "paired": deltas}

            lines += ["## %s set, %s" % (tag, label), "", "| design | P | R | F1 [95% CI] | clean flagged |",
                      "|---|---|---|---|---|"]
            for name, s in table.items():
                lines.append("| %s | %.2f | %.2f | %.2f [%.2f, %.2f] | %.0f%% |" % (
                    name, s["precision"], s["recall"], s["f1"], s["ci"][0], s["ci"][1], 100 * s["clean_flagged"]))
            lines += ["", "| full-agentic minus tool | difference [95% CI] |", "|---|---|"]
            for k, (d, lo, hi) in deltas.items():
                lines.append("| %s | %+.2f [%+.2f, %+.2f] |" % (k, d, lo, hi))
            lines.append("")
            print("\n".join(lines[-(len(table) + len(deltas) + 8):]), flush=True)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(args.out, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
