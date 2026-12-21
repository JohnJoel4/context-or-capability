#!/usr/bin/env python3
"""All paper figures, from results/raw via src/score.py. Run after score.py.

Style: one sans-serif type scale, recessive grid, thin marks, a validated categorical
palette in fixed order, direct labels where few series, vector PDF output.
"""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import (ROOT, MODELS, LABEL, CONDS, CLABEL, DEGRADED, SMALL, LARGE, load, wilson)

OUT = os.path.join(ROOT, "paper", "figures")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
OUTCOME_COLORS = {"correct": BLUE, "stale": ORANGE, "twin": MAGENTA, "sibling": YELLOW,
                  "other": VIOLET, "abstain": "#b5b5b5", "unparsed": "#e0e0e0"}
OUTCOME_LABEL = {"correct": "Correct", "stale": "Old value (stale)", "twin": "Twin entity's value",
                 "sibling": "Other entity in context", "other": "Number not in context",
                 "abstain": "UNKNOWN (abstain)", "unparsed": "Unparsed"}
SEQ_BLUES = ["#c6dbf7", "#8fbcef", "#5a9be6", "#257de0", "#1a5fae", "#10417a"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1, COL2 = 3.15, 6.5  # ACL single / double column widths (inches)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)


def xgrid(ax):
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)


def ygrid(ax):
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)


class Data:
    def __init__(self):
        self.qs, self.runs = load()
        self.ans = [q for q in self.qs if self.qs[q]["answerable"]]
        self.una = [q for q in self.qs if not self.qs[q]["answerable"]]
        self.S = json.load(open(os.path.join(ROOT, "results", "summary.json")))

    def has(self, name, mode="standard", cond="clean_pack"):
        d = self.runs.get((name, mode))
        qids = self.una if cond == "unanswerable" else self.ans
        return d is not None and all((q, cond) in d for q in qids)

    def outcomes(self, name, cond, mode="standard"):
        d = self.runs[(name, mode)]
        qids = self.una if cond == "unanswerable" else self.ans
        return [d[(q, cond)]["outcome"] for q in qids]

    def acc(self, name, cond, mode="standard"):
        o = self.outcomes(name, cond, mode)
        return wilson(sum(x == "correct" for x in o), len(o))

    def rate(self, name, cond, what, mode="standard"):
        o = self.outcomes(name, cond, mode)
        return wilson(sum(x == what for x in o), len(o))

    def gpu_models(self):
        return [m for m in MODELS if not m[0].endswith("-cpu") and self.has(m[0])]


def fig_headline(D):
    """Small model + clean pack vs large model under each degraded context."""
    if not (D.has(SMALL) and D.has(LARGE)):
        return
    conds = DEGRADED
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    ys = np.arange(len(conds))
    p, lo, hi = D.acc(SMALL, "clean_pack")
    ax.axvspan(100 * lo, 100 * hi, color=BLUE, alpha=0.12, lw=0, zorder=1)
    ax.axvline(100 * p, color=BLUE, lw=1.6, zorder=3)
    ax.text(100 * p - 2, -0.75, f"Qwen3 1.7B + clean pack: {100 * p:.1f}%", color=BLUE, ha="right",
            va="center", fontsize=6.8, fontweight="bold")
    for i, c in enumerate(conds):
        a, l, h = D.acc(LARGE, c)
        ax.barh(i, 100 * a, height=0.56, color=ORANGE, zorder=2)
        ax.errorbar(100 * a, i, xerr=[[100 * (a - l)], [100 * (h - a)]], fmt="none", ecolor=INK,
                    elinewidth=0.7, capsize=1.8, zorder=4)
        ax.text(max(100 * h, 100 * a) + 2.5 if a < 0.9 else 100 * a - 3, i + (0 if a < 0.9 else 0.0),
                f"{100 * a:.0f}%", va="center", ha="left" if a < 0.9 else "right", fontsize=6.8,
                color=INK if a < 0.9 else "white", fontweight="bold" if a >= 0.9 else "normal")
    others = [m for m in MODELS if m[0] in ("qwen3.5-9b",) and D.has(m[0])]
    for m in others:
        ax.scatter([100 * D.acc(m[0], c)[0] for c in conds], ys, marker="D", s=11, color=INK,
                   zorder=5, label=m[1] + " + degraded context")
    ax.set_yticks(ys, [CLABEL[c] for c in conds])
    ax.invert_yaxis()
    ax.set_ylim(len(conds) - 0.5, -1.2)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Accuracy (%), 200 questions, 95% CI")
    h = [Patch(color=ORANGE, label="Qwen3 8B + degraded context")]
    if others:
        h.append(Line2D([], [], marker="D", ls="", color=INK, ms=3.2, label="Qwen3.5 9B + degraded context"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1)
    xgrid(ax)
    save(fig, "fig1_headline")


def fig_heatmap(D):
    """Two panels: accuracy where the answer is in the context; abstention where it is not."""
    from matplotlib.colors import LinearSegmentedColormap
    models = D.gpu_models() + [m for m in MODELS if m[0].endswith("-cpu") and D.has(m[0])]
    left = ["clean_pack", "clean_plain", "buried", "noisy", "conflict_dated", "conflict_plain"]
    right = ["wrong_retrieval", "missing", "unanswerable", "stale_dated", "stale_plain"]
    blues = LinearSegmentedColormap.from_list("b", ["#f4f8fd"] + SEQ_BLUES)
    greens = LinearSegmentedColormap.from_list("g", ["#f3faf4", "#c4e6c9", "#8ccf96", "#4fb162", "#1d8f35", "#0b5e1f"])
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.24 * len(models) + 1.35),
                             gridspec_kw={"width_ratios": [len(left), len(right)], "wspace": 0.06})
    for ax, conds, cmap, what, title in (
            (axes[0], left, blues, "correct", "Answer is in the context: accuracy (%)"),
            (axes[1], right, greens, "abstain", "Answer is not in the context: says UNKNOWN (%)")):
        M = np.array([[100 * D.rate(m[0], c, what)[0] for c in conds] for m in models])
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.6,
                        color="white" if v >= 55 else INK)
        ax.set_xticks(range(len(conds)), [CLABEL[c] for c in conds], rotation=35, ha="right")
        ax.set_title(title, fontsize=7.3, loc="left", color=INK)
        ax.set_xticks(np.arange(-0.5, len(conds)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        n_gpu = len(D.gpu_models())
        if n_gpu < len(models):
            ax.axhline(n_gpu - 0.5, color=INK, lw=0.9)
    axes[0].set_yticks(range(len(models)), [m[1] for m in models])
    axes[1].set_yticks([])
    save(fig, "fig2_heatmap")


def fig_scaling(D):
    fam = [m for m in MODELS if m[0] in ("qwen3-0.6b-cpu", "qwen3-1.7b", "qwen3-4b-instruct", "qwen3-8b") and D.has(m[0])]
    if len(fam) < 2:
        return
    conds = [("clean_pack", BLUE), ("noisy", AQUA), ("conflict_dated", VIOLET), ("buried", ORANGE),
             ("conflict_plain", MAGENTA), ("wrong_retrieval", RED)]
    xs = [m[2] for m in fam]
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    for c, col in conds:
        v = [D.acc(m[0], c) for m in fam]
        y = [100 * a for a, _, _ in v]
        ax.fill_between(xs, [100 * l for _, l, _ in v], [100 * h for _, _, h in v], color=col, alpha=0.10, lw=0)
        ax.plot(xs, y, color=col, lw=1.6, marker="o", ms=3.6, mec="white", mew=0.8, label=CLABEL[c])
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{x:g}B" for x in xs])
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 1.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, handlelength=1.5, columnspacing=1)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Qwen3 model size (0.6B on CPU, others GPU)")
    ygrid(ax)
    save(fig, "fig3_scaling")


def fig_errors(D):
    """Where do wrong answers come from? Outcome composition per condition, small vs large."""
    models = [m for m in MODELS if m[0] in (SMALL, LARGE, "qwen3.5-9b") and D.has(m[0])]
    if not models:
        return
    conds = ["clean_plain", "buried", "noisy", "conflict_plain", "conflict_dated", "stale_plain",
             "wrong_retrieval", "missing"]
    order = ["correct", "stale", "twin", "sibling", "other", "abstain", "unparsed"]
    fig, axes = plt.subplots(1, len(models), figsize=(COL2, 2.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        for i, c in enumerate(conds):
            o = D.outcomes(m[0], c)
            left = 0
            for k in order:
                w = 100 * sum(x == k for x in o) / len(o)
                if w > 0:
                    ax.barh(i, w, left=left, height=0.66, color=OUTCOME_COLORS[k], edgecolor="white", lw=0.8)
                    if w >= 12:
                        ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6,
                                color="white" if k in ("correct", "other") else INK)
                left += w
        ax.set_title(m[1], loc="left", fontsize=7.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(conds)), [CLABEL[c] for c in conds])
    axes[0].invert_yaxis()
    fig.supxlabel("Share of 200 answers (%)", fontsize=7.5, y=0.11)
    handles = [Patch(color=OUTCOME_COLORS[k], label=OUTCOME_LABEL[k]) for k in order if k != "unparsed"]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.53, -0.02), handlelength=1, columnspacing=1)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig4_errors")


def dumbbell(ax, rows, left_lab, right_lab, cl, cr):
    for i, (lab, a, b) in enumerate(rows):
        ax.plot([100 * a, 100 * b], [i, i], color="#c8c8c8", lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter([100 * a], [i], s=24, color=cl, zorder=3, edgecolor="white", lw=0.8)
        ax.scatter([100 * b], [i], s=24, color=cr, zorder=3, edgecolor="white", lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-3, 103)
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=cl, label=left_lab, ms=4.5),
                       Line2D([], [], marker="o", ls="", color=cr, label=right_lab, ms=4.5)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2)


def fig_dated(D):
    rows = [(m[1], D.acc(m[0], "conflict_plain")[0], D.acc(m[0], "conflict_dated")[0])
            for m in MODELS if D.has(m[0]) and D.has(m[0], cond="conflict_dated")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(COL1, 0.22 * len(rows) + 0.75))
    dumbbell(ax, rows, "Plain old + new versions", "Same, with source + date tags", ORANGE, BLUE)
    ax.set_xlabel("Accuracy on conflicting versions (%)")
    save(fig, "fig5_dated_memory")


def fig_assume(D):
    models = [m for m in MODELS if D.has(m[0], "assume", "unanswerable") and D.has(m[0], "standard", "unanswerable")]
    if not models:
        return
    panels = [("unanswerable", "abstain", "Abstains on unanswerable (%)"),
              ("wrong_retrieval", "abstain", "Abstains on wrong retrieval (%)"),
              ("clean_plain", "correct", "Accuracy on clean context (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 0.22 * len(models) + 0.95), sharey=True)
    for ax, (c, what, title) in zip(axes, panels):
        rows = [(m[1], D.rate(m[0], c, what, "standard")[0], D.rate(m[0], c, what, "assume")[0]) for m in models]
        dumbbell(ax, rows, "Standard", "List missing info first", INK2, GREEN)
        ax.set_xlabel(title)
        if ax is not axes[1]:
            ax.get_legend().remove()
    fig.tight_layout()
    save(fig, "fig6_assume_prompt")


def fig_conflict_order(D):
    """Position bias under unresolvable (plain) conflicts: which version wins by order?"""
    import json as _j
    first = {}
    for l in open(os.path.join(ROOT, "data", "contexts.jsonl"), encoding="utf-8"):
        r = _j.loads(l)
        if r["condition"] == "conflict_plain":
            first[r["qid"]] = r["new_first"]
    models = [m for m in MODELS if D.has(m[0])]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(COL1, 0.22 * len(models) + 0.8))
    for i, m in enumerate(models):
        d = D.runs[(m[0], "standard")]
        res = {}
        for tag, nf in (("new first", True), ("old first", False)):
            q = [x for x in D.ans if first[x] == nf]
            res[tag] = 100 * sum(d[(x, "conflict_plain")]["outcome"] == "correct" for x in q) / len(q)
        ax.plot([res["old first"], res["new first"]], [i, i], color="#c8c8c8", lw=1.6, zorder=1)
        ax.scatter(res["old first"], i, s=24, color=ORANGE, zorder=3, edgecolor="white", lw=0.8)
        ax.scatter(res["new first"], i, s=24, color=BLUE, zorder=3, edgecolor="white", lw=0.8)
    ax.axvline(50, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(models)), [m[1] for m in models])
    ax.invert_yaxis()
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Picks the current value (%), plain conflict")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Current version listed first", ms=4.5),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="Old version listed first", ms=4.5)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2)
    save(fig, "fig7_conflict_order")


def fig_tradeoff(D):
    """Fix the context or buy a bigger model? For each model: accuracy with clean pack vs
    with each degraded context, all models, ordered by size."""
    models = D.gpu_models()
    if not models:
        return
    models = sorted(models, key=lambda m: (m[2], m[1]))
    conds = [("buried", ORANGE), ("noisy", AQUA), ("conflict_plain", MAGENTA)]
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    x = np.arange(len(models))
    ax.plot(x, [100 * D.acc(m[0], "clean_pack")[0] for m in models], color=BLUE, lw=1.8, marker="o",
            ms=4, mec="white", mew=0.8, label="Clean pack", zorder=3)
    for c, col in conds:
        ax.plot(x, [100 * D.acc(m[0], c)[0] for m in models], color=col, lw=1.2, marker="o", ms=3.2,
                mec="white", mew=0.6, label=CLABEL[c])
    ax.set_xticks(x, [m[1].replace(" ", "\n", 1) for m in models], fontsize=6.3)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Accuracy (%)")
    ygrid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.4, columnspacing=0.8)
    save(fig, "fig8_all_models")


def main():
    D = Data()
    for f in (fig_headline, fig_heatmap, fig_scaling, fig_errors, fig_dated, fig_assume,
              fig_conflict_order, fig_tradeoff):
        try:
            f(D)
            print("ok", f.__name__)
        except Exception as e:  # keep going so one missing run does not block the others
            print("SKIP", f.__name__, type(e).__name__, e)


if __name__ == "__main__":
    main()
