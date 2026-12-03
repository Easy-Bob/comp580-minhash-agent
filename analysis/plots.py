"""Tables and figures for the report, from results/ (live runs) and analysis/offline.json.

    .venv/bin/python analysis/plots.py      # writes figures/*.png and analysis/summary.json
"""

import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
INCOMING = os.path.join(ROOT, "Assignment2_COMP_580", "assignment2", "datasets", "%s", "env", "incoming")
DATASETS = ["tickets", "docs", "citations", "hosts", "configs", "code", "revisions", "logs"]
CONFIGS = ["baseline", "task", "content", "both"]
METRICS = ["passed", "tool_calls", "requests", "input_tokens", "wall_s"]
# categorical slots in fixed order (one per dataset; configs take slots 1-3)
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLOR = dict(zip(DATASETS, SLOTS)) | {"task": SLOTS[0], "content": SLOTS[1], "both": SLOTS[2]}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_runs():
    """{(dataset, config): [[task rows of run 0], [run 1], ...]} and index build times."""
    runs, builds = {}, {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "*", "*", "run*.jsonl"))):
        dataset, config = path.split(os.sep)[-3:-1]
        rows = [json.loads(line) for line in open(path)]
        if any(PROVIDER_FAULT in r.get("error", "") for r in rows for PROVIDER_FAULT in ("HTTP 402", "HTTP 429")):
            continue  # the provider refused calls (credits, rate limit): not a measurement of the agent
        if sum("tid" in r for r in rows) < len([n for n in os.listdir(INCOMING % dataset) if n.endswith(".json")]):
            continue  # unfinished (a run to resume, or a pilot): configs must be compared on the same tasks
        builds.setdefault((dataset, config), []).extend(r["index_build_s"] for r in rows if "index_build_s" in r)
        runs.setdefault((dataset, config), []).append([r for r in rows if "tid" in r])
    return runs, builds


def summarize(runs, builds):
    """Per dataset and config: the mean per task of each metric, as mean ± std over runs."""
    out = {}
    for (dataset, config), reps in runs.items():
        reps = [r for r in reps if r]
        if not reps:
            continue
        cell = {"runs": len(reps), "tasks": len(reps[0])}
        per_run = {m: [st.mean(float(t[m]) for t in rep) for rep in reps] for m in METRICS}
        for m, values in per_run.items():
            cell[m] = st.mean(values)
            cell[m + "_std"] = st.stdev(values) if len(values) > 1 else 0.0
        rows = [t for rep in reps for t in rep]
        reused = [t for t in rows if t["reused"]]
        cell["reuse_rate"] = len(reused) / len(rows)
        cell["false_reuse"] = sum(not t["passed"] for t in reused)
        cell["reused_n"] = len(reused)
        cell["errors"] = sum("error" in t for t in rows)
        build = st.mean(builds.get((dataset, config)) or [0.0])
        cell["overhead_ms"] = 1000 * (st.mean(t["lookup_s"] + t["content_s"] for t in rows) + build / len(reps[0]))
        chars_in = sum(t.get("content_chars_in", 0) for t in rows)
        cell["content_saved"] = 1 - sum(t.get("content_chars_out", 0) for t in rows) / chars_in if chars_in else None
        cell["content_shortened"] = sum(t.get("content_diff", 0) + t.get("content_identical", 0)
                                        + t.get("content_quote", 0) for t in rows) / len(reps)
        out[f"{dataset}/{config}"] = cell
    return out


def change(summary, dataset, config, metric):
    base, cell = summary.get(f"{dataset}/baseline"), summary.get(f"{dataset}/{config}")
    if not base or not cell or not base[metric]:
        return None
    return 100 * (cell[metric] - base[metric]) / base[metric]


def fig_efficiency(summary):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    markers = {"task": "o", "content": "s", "both": "D"}
    for d in DATASETS:
        for c in ("task", "content", "both"):
            saved = change(summary, d, c, "input_tokens")
            if saved is None:
                continue
            delta = 100 * (summary[f"{d}/{c}"]["passed"] - summary[f"{d}/baseline"]["passed"])
            ax.scatter(-saved, delta, s=42, marker=markers[c], color=COLOR[d], edgecolor="white", linewidth=1.2, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("Input tokens saved vs baseline (%)")
    ax.set_ylabel("Accuracy change (percentage points)")
    data = [plt.Line2D([], [], marker="o", linestyle="", color=COLOR[d], label=d) for d in DATASETS]
    shapes = [plt.Line2D([], [], marker=m, linestyle="", color=MUTED, label=c) for c, m in markers.items()]
    ax.legend(handles=data + shapes, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.set_title("Efficiency vs correctness (one mark per dataset and config)", loc="left", fontsize=10, color=INK)
    fig.savefig(os.path.join(FIG, "fig1_efficiency.png"))
    plt.close(fig)


def fig_threshold(offline):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for d in DATASETS:
        rows = offline["datasets"][d]["sweep"]
        guarded = [r for r in rows if r["guard"]]
        bare = [r for r in rows if not r["guard"]]
        axes[0].plot([r["tau"] for r in guarded], [100 * r["reused"] / r["tasks"] for r in guarded],
                     color=COLOR[d], linewidth=2, marker="o", markersize=3, label=d)
        axes[1].plot([r["tau"] for r in bare], [100 * r["false"] / r["reused"] if r["reused"] else 0 for r in bare],
                     color=COLOR[d], linewidth=2, marker="o", markersize=3)
    axes[1].plot(guarded and [r["tau"] for r in guarded], [0] * len(guarded), color=INK, linewidth=1.2,
                 linestyle="--", label="with key guard, calibrated τ (all datasets)")
    axes[0].set_title("(a) Reuse rate, with guard", loc="left", fontsize=9)
    axes[1].set_title("(b) False reuses, no guard", loc="left", fontsize=9)
    axes[0].set_ylabel("% of incoming tasks")
    axes[1].set_ylabel("% of reused answers that fail")
    for ax in axes[:2]:
        ax.set_xlabel("Task threshold τ")
    sweep = [r for r in offline["content_sweep"] if r["max_ratio"] == 0.75]
    for d in ("hosts", "configs", "code", "revisions", "logs"):
        pts = [r for r in sweep if r["dataset"] == d]
        axes[2].plot([r["min_sim"] for r in pts], [100 * r["saved"] for r in pts], color=COLOR[d], linewidth=2,
                     marker="o", markersize=3)
    axes[2].set_title("(c) Content savings (dry run)", loc="left", fontsize=9)
    axes[2].set_xlabel("Content MIN_SIM")
    axes[2].set_ylabel("% characters saved")
    handles = [plt.Line2D([], [], color=COLOR[d], linewidth=2, label=d) for d in DATASETS]
    handles.append(plt.Line2D([], [], color=INK, linewidth=1.2, linestyle="--", label="guard on: 0 false at calibrated τ"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_threshold.png"))
    plt.close(fig)


def fig_datasets(summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=False)
    width = 0.26
    for ax, metric, title in ((axes[0], "input_tokens", "(a) Input tokens saved"),
                              (axes[1], "tool_calls", "(b) Tool calls saved")):
        for k, c in enumerate(("task", "content", "both")):
            values = [-(change(summary, d, c, metric) or 0) for d in DATASETS]
            ax.bar([i + (k - 1) * width for i in range(len(DATASETS))], values, width - 0.03, color=COLOR[c], label=c)
        ax.set_xticks(range(len(DATASETS)), DATASETS, rotation=40, ha="right")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_ylabel("% vs baseline")
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_datasets.png"))
    plt.close(fig)


def fig_overhead(summary):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    width = 0.38
    xs = range(len(DATASETS))
    overhead = [summary.get(f"{d}/both", {}).get("overhead_ms", 0) / 1000 for d in DATASETS]
    saved = [summary[f"{d}/baseline"]["wall_s"] - summary[f"{d}/both"]["wall_s"]
             if f"{d}/both" in summary and f"{d}/baseline" in summary else 0 for d in DATASETS]
    ax.bar([x - width / 2 for x in xs], overhead, width - 0.03, color=SLOTS[1], label="MinHash + content overhead")
    ax.bar([x + width / 2 for x in xs], [max(s, 1e-4) for s in saved], width - 0.03, color=SLOTS[0],
           label="agent time saved (baseline − both)")
    ax.set_yscale("log")
    ax.set_xticks(list(xs), DATASETS, rotation=40, ha="right")
    ax.set_ylabel("seconds per task (log)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Computational overhead vs savings (both config)", loc="left", fontsize=10, color=INK)
    fig.savefig(os.path.join(FIG, "fig4_overhead.png"))
    plt.close(fig)


def fig_similarity(offline):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    tops = [t for d in DATASETS for t in offline["datasets"][d]["top"]]
    bins = [i / 20 for i in range(21)]
    ax.hist([[t["score"] for t in tops if t["pass"]], [t["score"] for t in tops if not t["pass"]]], bins=bins,
            stacked=True, color=[SLOTS[0], SLOTS[1]], edgecolor="white", linewidth=1,
            label=["its answer passes (duplicate)", "its answer fails (hard negative / unrelated)"])
    ax.set_xlabel("Estimated Jaccard of the most similar history record")
    ax.set_ylabel("incoming tasks")
    ax.legend(fontsize=8, loc="upper center")
    ax.set_title("Similarity alone does not separate duplicates from hard negatives", loc="left", fontsize=10, color=INK)
    fig.savefig(os.path.join(FIG, "fig5_similarity.png"))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    offline = json.load(open(os.path.join(HERE, "offline.json")))
    runs, builds = load_runs()
    summary = summarize(runs, builds)
    json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    fig_threshold(offline)
    fig_similarity(offline)
    if summary:
        fig_efficiency(summary)
        fig_datasets(summary)
        fig_overhead(summary)
    print("wrote", FIG, "and", os.path.join(HERE, "summary.json"), f"({len(summary)} dataset/config cells)")


if __name__ == "__main__":
    main()
