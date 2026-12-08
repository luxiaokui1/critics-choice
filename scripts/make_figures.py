"""Figures for the report and slides, read from analyze_results.py summaries.

  fig_f1.png      family-matched F1 with 95% bootstrap CI, every arm, easy vs hard
  fig_cost.png    family F1 against tokens per case (hard set)

Usage: python scripts/make_figures.py <easy summary.json> <hard summary.json> <out dir> [model label]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.analyze_results import ARM_ORDER  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
KIND_COLOR = {"chance": "#9c9c9c", "rules": "#257de0", "single": "#f47230", "agents": "#00b894"}
KIND_LABEL = {"chance": "chance floor", "rules": "rules only (no LLM)",
              "single": "one LLM call", "agents": "multi-agent"}
NICE = {"chance (2 random lines)": "chance (2 random lines)", "rules-only": "14 rules only",
        "single-llm": "single LLM", "single-llm-anchored": "single LLM + line numbers",
        "single-llm-scanner": "single LLM + 14 rules", "single-llm-rag": "single LLM + RAG",
        "single-llm-vote5": "single LLM, 5-vote", "multi-llm-no-critic": "agents, no Critic",
        "full-agentic": "agents + Critic (full)"}


def kind(arm):
    if arm.startswith("chance"):
        return "chance"
    if arm == "rules-only":
        return "rules"
    return "agents" if arm in ("multi-llm-no-critic", "full-agentic") else "single"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_f1(easy, hard, out, label):
    arms = [a for a in ARM_ORDER if a in easy["arms"] or a in hard["arms"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(arms) + 1.4), sharey=True)
    for ax, summary, title in ((axes[0], easy, "easy set (100 tutorial PRs)"),
                               (axes[1], hard, "hard set (60 realistic PRs)")):
        for i, arm in enumerate(arms):
            e = summary["arms"].get(arm)
            if not e:
                continue
            f = e["family"]
            y = len(arms) - 1 - i
            color = KIND_COLOR[kind(arm)]
            ax.barh(y, f["f1"], height=0.55, color=color)
            ax.plot(f["f1_ci95"], [y, y], color=TEXT, linewidth=1.2)
            ax.text(min(f["f1_ci95"][1], 1.0) + 0.02, y, "%.2f" % f["f1"], va="center",
                    fontsize=8.5, color=TEXT)
        ax.set_xlim(0, 1.12)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel("F1 (file + line ±2 + CWE family), 95% CI", fontsize=9, color=MUTED)
        style(ax)
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([NICE.get(a, a) for a in reversed(arms)])
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KIND_COLOR]
    fig.legend(handles, [KIND_LABEL[k] for k in KIND_COLOR], loc="lower center", ncol=4,
               frameon=False, fontsize=9)
    fig.suptitle("Who finds the bug? %s" % label, fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(out, "fig_f1.png"), dpi=200)
    plt.close(fig)


def fig_cost(hard, out, label):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for arm in ARM_ORDER:
        e = hard["arms"].get(arm)
        if not e or arm.startswith("chance"):
            continue
        x = max(e["mean_tokens"], 30)          # rules use no tokens: pin to the left edge
        ax.scatter(x, e["family"]["f1"], s=60, color=KIND_COLOR[kind(arm)],
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(NICE.get(arm, arm), (x, e["family"]["f1"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("tokens per review (log; rules-only uses none)", fontsize=9, color=MUTED)
    ax.set_ylabel("family F1, hard set", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1)
    ax.set_title("More tokens did not buy more accuracy (%s)" % label, fontsize=10.5,
                 color=TEXT, loc="left")
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_cost.png"), dpi=200)
    plt.close(fig)


def main():
    easy_path, hard_path, out = sys.argv[1:4]
    label = sys.argv[4] if len(sys.argv) > 4 else ""
    with open(easy_path, encoding="utf-8") as handle:
        easy = json.load(handle)
    with open(hard_path, encoding="utf-8") as handle:
        hard = json.load(handle)
    os.makedirs(out, exist_ok=True)
    fig_f1(easy, hard, out, label)
    fig_cost(hard, out, label)
    print("wrote", os.path.join(out, "fig_f1.png"), os.path.join(out, "fig_cost.png"))


if __name__ == "__main__":
    main()
