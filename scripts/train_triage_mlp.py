"""A tiny neural network that triages diffs as "risky" or "clean" (weeks 2-3).

Same recipe as the course's ann_can_diag notebook: numbers in, a small
nn.Sequential of Linear/ReLU layers, BCEWithLogitsLoss, Adam, plus a logistic
regression baseline. The "numbers" here are the embeddings (week 5) of the
lines a PR adds, so the network never sees the answer key, only code.

Question it answers: can a model this cheap (no LLM call at review time)
decide which diffs deserve the expensive multi-agent review?

  * train on the 100 easy cases, test on the 60 hard ones (a distribution
    shift: longer, realistic code);
  * shuffled-label control: train on permuted labels; test accuracy must fall
    to chance, otherwise the pipeline leaks the answer.

Usage: python scripts/train_triage_mlp.py
"""
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evoagent.course_extensions import EmbeddingClient, added_code  # noqa: E402
from evoagent.evaluation_harness import load_jsonl  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200


def features(cases, embedder):
    texts = [added_code(c["diff"]) or c["diff"] for c in cases]
    x = np.array(embedder.embed(texts), dtype=np.float32)
    y = np.array([1.0 if c["expected_findings"] else 0.0 for c in cases], dtype=np.float32)
    return x, y


def make_mlp(n_in):
    layers = []
    layers.append(nn.Linear(n_in, 16))   # 3072 embedding numbers -> 16
    layers.append(nn.ReLU())             # keep positives, zero negatives
    layers.append(nn.Linear(16, 8))      # 16 -> 8
    layers.append(nn.ReLU())
    layers.append(nn.Linear(8, 1))       # 8 -> one "risk" score per diff
    return nn.Sequential(*layers)


def train_mlp(x, y, seed):
    torch.manual_seed(seed)
    model = make_mlp(x.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()                            # how wrong we are
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1)
    for _ in range(EPOCHS):
        optimiser.zero_grad()            # clear last round's gradients
        loss = loss_fn(model(xt), yt)
        loss.backward()                  # work out which way to nudge each weight
        optimiser.step()                 # nudge the weights
    return model


def scores(model, x):
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(x))).squeeze(1).numpy()


def report(name, y, p):
    acc = float(((p >= 0.5) == (y == 1)).mean())
    auc = float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")
    recall = float(((p >= 0.5) & (y == 1)).sum() / max(1, (y == 1).sum()))
    flagged = float((p >= 0.5).mean())
    return {"model": name, "accuracy": acc, "auroc": auc, "risky_recall": recall,
            "share_flagged": flagged}


def main():
    embedder = EmbeddingClient(os.environ.get("GEMINI_API_KEY", "cached-only"))
    easy = load_jsonl(os.path.join(ROOT, "evaluation_data", "pr_diff_100.jsonl"))
    hard = load_jsonl(os.path.join(ROOT, "evaluation_data", "pr_diff_hard_60.jsonl"))
    x_tr, y_tr = features(easy, embedder)
    x_te, y_te = features(hard, embedder)

    rows = []
    mlp_runs, shuffled_runs = [], []
    for seed in SEEDS:
        mlp_runs.append(report("mlp", y_te, scores(train_mlp(x_tr, y_tr, seed), x_te)))
        rng = np.random.default_rng(seed)
        y_perm = rng.permutation(y_tr)                     # validity check: labels shuffled
        shuffled_runs.append(report("mlp-shuffled", y_te, scores(train_mlp(x_tr, y_perm, seed), x_te)))
    for name, runs in (("mlp (5 seeds)", mlp_runs), ("mlp, shuffled labels (5 seeds)", shuffled_runs)):
        row = {"model": name}
        for key in ("accuracy", "auroc", "risky_recall", "share_flagged"):
            vals = [r[key] for r in runs]
            row[key] = float(np.mean(vals))
            row[key + "_sd"] = float(np.std(vals))
        rows.append(row)
    logreg = LogisticRegression(max_iter=2000, C=1.0).fit(x_tr, y_tr)
    rows.append(report("logistic regression", y_te, logreg.predict_proba(x_te)[:, 1]))
    rows.append(report("always 'risky'", y_te, np.ones_like(y_te)))

    # In-distribution check: 5-fold cross-validation inside each set, folds split by
    # repository so near-duplicate diffs from one repo never sit on both sides.
    from sklearn.model_selection import GroupKFold
    for set_name, cases, x, y in (("easy", easy, x_tr, y_tr), ("hard", hard, x_te, y_te)):
        groups = [c["repository"] for c in cases]
        preds = np.zeros_like(y)
        for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(x, y, groups)):
            preds[te] = scores(train_mlp(x[tr], y[tr], k), x[te])
        rows.append(report("mlp, 5-fold CV inside %s set" % set_name, y, preds))

    print("train: %d easy cases (%d risky) | test: %d hard cases (%d risky)" % (
        len(y_tr), int(y_tr.sum()), len(y_te), int(y_te.sum())))
    print("| model | accuracy | AUROC | risky recall | share flagged |")
    print("|---|---|---|---|---|")
    for r in rows:
        sd = lambda k: (" ± %.2f" % r[k + "_sd"]) if k + "_sd" in r else ""
        print("| %s | %.2f%s | %.2f%s | %.2f | %.2f |" % (
            r["model"], r["accuracy"], sd("accuracy"), r["auroc"], sd("auroc"),
            r["risky_recall"], r["share_flagged"]))
    out = os.path.join(ROOT, "output", "triage_mlp.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


if __name__ == "__main__":
    random.seed(0)
    main()
