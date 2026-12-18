"""Offline evaluation of content-level reuse (no LLM calls).

For every scenario of every corpus dataset, replays the read pattern of an agent that
reads each scenario file once, in sorted order, through the real Spartacus `read_file`
tool wrapped by ContentReuser. Reports characters (and chars/4 token estimates) sent vs.
original, the number of compressed outputs and the processing overhead. Every compressed
output is checked inside content.py to rebuild the original exactly.

    python offline_content_eval.py
    python offline_content_eval.py --sweep     # threshold x min_savings -> results/content_sweep.csv
"""

import argparse
import csv
import os
import sys

import paths
from content import ContentReuser

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = paths.datasets_dir()
sys.path.insert(0, paths.spartacus_dir())
from spartacus import tools  # noqa: E402

CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]


def evaluate(dataset, threshold=0.5, min_savings=0.3):
    scen_root = os.path.join(DATASETS, dataset, "env", "scenarios")
    totals = {"dataset": dataset, "threshold": threshold, "min_savings": min_savings, "scenarios": 0,
              "outputs": 0, "reused": 0, "chars_original": 0, "chars_sent": 0, "overhead_ms": 0.0}
    for sid in sorted(os.listdir(scen_root)):
        workdir = os.path.join(scen_root, sid)
        core = {t.name: t for t in tools.core_tools(workdir)}
        reuser = ContentReuser(threshold=threshold, min_savings=min_savings)
        read_file = reuser.wrap([core["read_file"]])[0]
        files = core["list_files"].run("**/*").split("\n")
        for path in files:
            read_file.run(path=path)
        totals["scenarios"] += 1
        for k in ("outputs", "reused", "chars_original", "chars_sent"):
            totals[k] += reuser.stats[k]
        totals["overhead_ms"] += reuser.stats["overhead_s"] * 1000
    totals["saved_pct"] = round(100.0 * (1 - totals["chars_sent"] / float(totals["chars_original"])), 1)
    totals["tokens_original"] = totals["chars_original"] // 4
    totals["tokens_sent"] = totals["chars_sent"] // 4
    totals["overhead_ms"] = round(totals["overhead_ms"], 1)
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=CORPUS)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if not args.sweep:
        for dataset in args.datasets:
            t = evaluate(dataset)
            print("%-10s files=%4d compressed=%4d tokens %7d -> %7d  saved %5.1f%%  overhead %.0f ms" % (
                dataset, t["outputs"], t["reused"], t["tokens_original"], t["tokens_sent"], t["saved_pct"],
                t["overhead_ms"]))
        return
    rows = []
    for dataset in args.datasets:
        for threshold in (0.3, 0.5, 0.7, 0.9):
            for min_savings in (0.1, 0.3, 0.5):
                rows.append(evaluate(dataset, threshold, min_savings))
                print(dataset, threshold, min_savings, rows[-1]["saved_pct"])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "content_sweep.csv")
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
