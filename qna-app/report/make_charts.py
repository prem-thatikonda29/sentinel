"""Redraw report charts from saved results.   Run:  .venv/bin/python report/make_charts.py

Deep-question counts use the saved JSON plus one reviewed correction: in the gpt-5.4-mini
full-paper arm, the answer "approximately 745GB" for the C4 dataset size is correct (the paper
gives both 745 GB and about 750 GB) but the automatic pattern expected "750".
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
TEAL, GREY, RED, INK, SAND = "#2A7F78", "#B8BDC6", "#C2543D", "#1F2A44", "#D9A441"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK})

NAMES = {"attention_is_all_you_need": "Attention", "bart": "BART", "bert": "BERT", "gpt3": "GPT-3", "t5": "T5"}


def context_window():
    r = json.load(open(OUT / "results.json"))
    docs = list(r)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.36
    xs = range(len(docs))
    a = [r[d]["context_test"]["naive_rouge"]["rougeL"] for d in docs]
    b = [r[d]["short"]["rouge"]["rougeL"] for d in docs]
    ba = ax.bar([x - w / 2 for x in xs], a, w, color=SAND, label="Truncated to first window")
    bb = ax.bar([x + w / 2 for x in xs], b, w, color=TEAL, label="Map-reduce over all chunks")
    for bars in (ba, bb):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.2f}",
                    ha="center", fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{NAMES[d]}\n{r[d]['tokens'] // 1000}k tokens" for d in docs], fontsize=9)
    ax.set_ylabel("ROUGE-L vs reference summary")
    ax.set_ylim(0, 0.8)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(OUT / "context_window.png", dpi=200)
    plt.close(fig)


def prompts():
    r = json.load(open(OUT / "results.json"))
    variants = list(next(iter(r.values()))["prompts"])
    means = [sum(d["prompts"][v]["rouge"]["rougeL"] for d in r.values()) / len(r) for v in variants]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar(variants, means, color=[GREY, GREY, GREY, TEAL, TEAL], width=0.6)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 0.006, f"{m:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("Mean ROUGE-L (5 papers)")
    ax.set_ylim(0, 0.4)
    fig.tight_layout()
    fig.savefig(OUT / "prompt_comparison.png", dpi=200)
    plt.close(fig)


def deep():
    """Two runs of deep_eval.py. Truncated and retrieval arms use the default model (gpt-5.4-mini) in
    both runs, so differences between runs for those arms are sampling variance. Only the full-paper
    arm changed model: gpt-4.1-mini in run 1, gpt-5.4-mini in run 2."""
    runs = {}
    for label, f, full_model in (("Run 1", "deep_results_run1.json", "gpt-4.1-mini"),
                                 ("Run 2", "deep_results_run2.json", "gpt-5.4-mini")):
        items = json.load(open(OUT / f))["items"]
        counts = {s: {"correct": 0, "declined": 0, "wrong": 0} for s in ("truncated", "retrieval", "full")}
        for it in items:
            if it["zone"] != "deep":
                continue
            for s in counts:
                o = it[s]["outcome"]
                if label == "Run 2" and s == "full" and it["doc"] == "t5" and "745" in it[s]["answer"]:
                    o = "correct"  # reviewed correction, see module docstring
                counts[s][o] += 1
        runs[label] = {"full_model": full_model, "counts": counts}
    json.dump(runs, open(OUT / "deep_summary_reviewed.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    colors = {"correct": TEAL, "declined": GREY, "wrong": RED}
    for ax, (label, run) in zip(axes, runs.items()):
        counts = run["counts"]
        for i, s in enumerate(("truncated", "retrieval", "full")):
            bottom = 0
            for o in ("correct", "declined", "wrong"):
                v = counts[s][o]
                ax.bar(i, v, bottom=bottom, color=colors[o], width=0.62, label=o if (ax is axes[0] and i == 0) else None)
                if v:
                    ax.text(i, bottom + v / 2, str(v), ha="center", va="center", fontsize=9,
                            color="white" if o != "declined" else INK)
                bottom += v
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Truncated", "Retrieval", f"Full paper\n({run['full_model']})"], fontsize=8.5)
        ax.set_title(label, fontsize=10)
    axes[0].set_ylabel("Questions (facts beyond the first window)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=3)
    fig.text(0.5, 0.005, "Truncated and retrieval arms used gpt-5.4-mini in both runs.", ha="center", fontsize=8, color="#5B6477")
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(OUT / "deep_questions.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    context_window()
    prompts()
    deep()
    print("charts written")
