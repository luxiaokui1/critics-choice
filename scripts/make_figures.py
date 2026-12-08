"""Figures for the report and slides, read from analyze_results.py summaries.

  fig_f1_<n>.png  family-matched F1 with 95% bootstrap CI, every arm, easy vs hard
  fig_cost.png    family F1 against tokens per case (hard set), all models

Usage: python scripts/make_figures.py OUT_DIR "Qwen2.5-14B:easy.json:hard.json" ["Qwen2.5-72B:..."]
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
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_f1(easy, hard, out, label):
    arms = [a for a in ARM_ORDER if a in easy["arms"] or a in hard["arms"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.38 * len(arms) + 1.5), sharey=True)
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
                    fontsize=10, color=TEXT)
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel("family F1, 95% CI", fontsize=10, color=MUTED)
        style(ax)
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([NICE.get(a, a) for a in reversed(arms)])
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KIND_COLOR]
    fig.legend(handles, [KIND_LABEL[k] for k in KIND_COLOR], loc="lower center", ncol=4,
               frameon=False, fontsize=10)
    fig.suptitle("Who finds the bug? %s" % label, fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(out, "fig_f1.png"), dpi=200)
    plt.close(fig)


COST_ARMS = ["rules-only", "single-llm", "single-llm-scanner", "multi-llm-no-critic", "full-agentic"]
LABEL_AT = {"rules-only": (8, 4, "left"), "single-llm": (8, -4, "left"),
            "single-llm-anchored": (8, 2, "left"), "single-llm-scanner": (8, 4, "left"),
            "single-llm-rag": (-8, 6, "right"), "single-llm-vote5": (8, 6, "left"),
            "multi-llm-no-critic": (-10, -4, "right"), "full-agentic": (8, 4, "left")}


def fig_cost(hard_by_model, out):
    """Family F1 vs tokens per review on the hard set; one marker shape per model."""
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    markers = ["o", "s"]
    for (model, hard), marker in zip(hard_by_model, markers):
        for arm in COST_ARMS:                  # the rest are in the table
            e = hard["arms"].get(arm)
            if not e:
                continue
            x = max(e["mean_tokens"], 30)      # rules use no tokens: pin to the left edge
            y = e["family"]["f1"]
            ax.scatter(x, y, s=55, marker=marker, color=KIND_COLOR[kind(arm)],
                       edgecolor="white", linewidth=1.5, zorder=3)
            if marker == "o":                  # label each arm once (first model)
                dx, dy, ha = LABEL_AT.get(arm, (8, 4, "left"))
                ax.annotate(NICE.get(arm, arm), (x, y), xytext=(dx, dy), ha=ha,
                            textcoords="offset points", fontsize=10, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(20, 40000)
    ax.set_ylim(-0.04, 1)
    ax.set_xlabel("tokens per review (log scale; rules use none)", fontsize=10, color=MUTED)
    ax.set_ylabel("family F1", fontsize=10, color=MUTED)
    ax.set_title("9-14x more tokens, still below the rules (hard set)", fontsize=11, color=TEXT, loc="left")
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=MUTED, markersize=7)
               for m in markers[:len(hard_by_model)]]
    ax.legend(handles, [m for m, _ in hard_by_model], loc="upper right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_cost.png"), dpi=200)
    plt.close(fig)


def main():
    """make_figures.py OUT_DIR LABEL:EASY.json:HARD.json [LABEL:EASY.json:HARD.json ...]
    fig_f1 is drawn for every model (fig_f1_<n>.png); fig_cost overlays all models."""
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    hards = []
    for n, spec in enumerate(sys.argv[2:]):
        label, easy_path, hard_path = spec.split(":")
        with open(easy_path, encoding="utf-8") as handle:
            easy = json.load(handle)
        with open(hard_path, encoding="utf-8") as handle:
            hard = json.load(handle)
        fig_f1(easy, hard, out, label)
        os.replace(os.path.join(out, "fig_f1.png"), os.path.join(out, "fig_f1_%d.png" % n))
        hards.append((label, hard))
    fig_cost(hards, out)
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
