"""Aggregate results/<run>/*/*.jsonl and the offline sweeps into tables and plots.

    python make_report.py --run main --limit 20   # -> results/main/summary.csv, summary.md, plots/*.png
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
ORDER = ["baseline", "task", "content", "both"]
COLORS = {"baseline": "#6b7280", "task": "#2563eb", "content": "#16a34a", "both": "#9333ea"}
METRICS = ["accuracy", "tool_calls", "requests", "input_tokens", "time_s", "overhead_s", "reuse_rate"]


def load(run, limit=0):
    """Per-task rows; with ``limit``, only tasks with seq <= limit so every config covers the same tasks."""
    rows = []
    base = os.path.join(ROOT, "results", run)
    for dataset in sorted(os.listdir(base)):
        folder = os.path.join(base, dataset)
        if not os.path.isdir(folder) or dataset == "plots":
            continue
        for name in os.listdir(folder):
            if name.endswith(".jsonl"):
                rows += [json.loads(line) for line in open(os.path.join(folder, name), encoding="utf-8")]
    return [r for r in rows if not limit or r["seq"] <= limit]


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["config"])].append(row)
        groups[("ALL", row["config"])].append(row)
    table = []
    for (dataset, config), items in groups.items():
        n = len(items)
        table.append({
            "dataset": dataset, "config": config, "tasks": n,
            "accuracy": round(100.0 * sum(r["passed"] for r in items) / n, 1),
            "tool_calls": sum(r["tool_calls"] for r in items),
            "requests": sum(r["requests"] for r in items),
            "input_tokens": sum(r["input_tokens"] for r in items),
            "time_s": round(sum(r["time_s"] for r in items), 1),
            "overhead_s": round(sum(r["policy_overhead_s"] + r["content_overhead_s"] for r in items), 3),
            "reuse_rate": round(100.0 * sum(r["reused"] for r in items) / n, 1),
            "wrong_reuse": sum(r["reused"] and not r["passed"] for r in items),
        })
    table.sort(key=lambda r: (r["dataset"] == "ALL", r["dataset"], ORDER.index(r["config"])))
    return table


def write_tables(table, out):
    with open(os.path.join(out, "summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    base = {r["dataset"]: r for r in table if r["config"] == "baseline"}
    lines = ["| dataset | config | acc % | tool calls | requests | input tokens | time s | overhead s | reused % | wrong reuse |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        b = base.get(r["dataset"])
        tok = "%d" % r["input_tokens"]
        if b and r["config"] != "baseline" and b["input_tokens"]:
            tok += " (%+.0f%%)" % (100.0 * (r["input_tokens"] / b["input_tokens"] - 1))
        lines.append("| %s | %s | %.1f | %d | %d | %s | %.0f | %.2f | %.0f | %d |" % (
            r["dataset"], r["config"], r["accuracy"], r["tool_calls"], r["requests"], tok, r["time_s"],
            r["overhead_s"], r["reuse_rate"], r["wrong_reuse"]))
    with open(os.path.join(out, "summary.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def bar_by_dataset(table, metric, ylabel, path):
    datasets = [d for d in dict.fromkeys(r["dataset"] for r in table) if d != "ALL"]
    width = 0.2
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(datasets)), 3.6))
    for k, config in enumerate(ORDER):
        values = [next((r[metric] for r in table if r["dataset"] == d and r["config"] == config), 0) for d in datasets]
        ax.bar([i + (k - 1.5) * width for i in range(len(datasets))], values, width, label=config, color=COLORS[config])
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def efficiency_vs_correctness(table, path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    base = {r["dataset"]: r["input_tokens"] for r in table if r["config"] == "baseline"}
    for r in table:
        if r["dataset"] == "ALL" or not base.get(r["dataset"]):
            continue
        ax.scatter(100.0 * r["input_tokens"] / base[r["dataset"]], r["accuracy"], color=COLORS[r["config"]], s=30)
        ax.annotate(r["dataset"][:4], (100.0 * r["input_tokens"] / base[r["dataset"]], r["accuracy"]),
                    fontsize=6, xytext=(3, 2), textcoords="offset points")
    for config in ORDER:
        ax.scatter([], [], color=COLORS[config], label=config)
    ax.set_xlabel("input tokens (% of baseline)")
    ax.set_ylabel("verified accuracy (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overhead_vs_savings(table, path):
    base = {r["dataset"]: r["time_s"] for r in table if r["config"] == "baseline"}
    rows = [r for r in table if r["dataset"] != "ALL" and r["config"] != "baseline" and r["dataset"] in base]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in rows:
        saved = base[r["dataset"]] - r["time_s"]
        ax.scatter(r["overhead_s"], saved, color=COLORS[r["config"]], s=30)
    for config in ORDER[1:]:
        ax.scatter([], [], color=COLORS[config], label=config)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("MinHash overhead per dataset (s)")
    ax.set_ylabel("wall-clock time saved vs baseline (s)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_plot(path):
    sweep = os.path.join(ROOT, "results", "threshold_sweep.csv")
    if not os.path.exists(sweep):
        return
    rows = list(csv.DictReader(open(sweep)))
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, validate, title in ((axes[0], "True", "MinHash + validation key"),
                                (axes[1], "False", "MinHash similarity only")):
        for d in datasets:
            pts = [r for r in rows if r["dataset"] == d and r["validate"] == validate]
            taus = [float(r["tau"]) for r in pts]
            ax.plot(taus, [int(r["reused_correct"]) for r in pts], marker="o", ms=3, label=d)
            wrong = [int(r["reused_wrong"]) for r in pts]
            ax.plot(taus, wrong, ls="--", lw=0.8, color=ax.lines[-1].get_color())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("similarity threshold tau")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("reuses (solid: correct, dashed: wrong)")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    parser.add_argument("--limit", type=int, default=0, help="only tasks with seq <= limit (0 = all)")
    args = parser.parse_args()
    out = os.path.join(ROOT, "results", args.run)
    plots = os.path.join(out, "plots")
    os.makedirs(plots, exist_ok=True)
    threshold_plot(os.path.join(plots, "threshold_sweep.png"))
    rows = load(args.run, args.limit)
    if not rows:
        print("no per-task results under", out)
        return
    table = summarise(rows)
    write_tables(table, out)
    bar_by_dataset(table, "accuracy", "verified accuracy (%)", os.path.join(plots, "accuracy_by_dataset.png"))
    bar_by_dataset(table, "input_tokens", "input tokens", os.path.join(plots, "tokens_by_dataset.png"))
    bar_by_dataset(table, "tool_calls", "tool calls", os.path.join(plots, "tool_calls_by_dataset.png"))
    bar_by_dataset(table, "time_s", "total time (s)", os.path.join(plots, "time_by_dataset.png"))
    efficiency_vs_correctness(table, os.path.join(plots, "efficiency_vs_correctness.png"))
    overhead_vs_savings(table, os.path.join(plots, "overhead_vs_savings.png"))
    print("plots in", plots)


if __name__ == "__main__":
    main()
