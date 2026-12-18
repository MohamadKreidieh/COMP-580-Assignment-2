"""Offline evaluation of task-level reuse (no LLM calls).

Replays each dataset's incoming tasks in `seq` order through TaskReusePolicy. A reused
answer is graded with the dataset's own verify.py. A task the policy declines is treated
as solved by a *perfect* agent: its labelled answer is indexed, as the live runner would
index a verified agent answer. This shows the policy's precision and recall separately
from agent error.

Hidden labels are read HERE ONLY, to score decisions and to simulate the perfect agent.
policy.py never sees them.

    python offline_task_eval.py                      # calibrated tau, every dataset
    python offline_task_eval.py --sweep              # threshold sweep -> results/threshold_sweep.csv
"""

import argparse
import csv
import importlib.util
import json
import os

import paths
from policy import CORPUS, TaskReusePolicy

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = paths.datasets_dir()
ALL = ["tickets", "bugs", "docs", "citations"] + list(CORPUS)


def load_verifier(dataset):
    path = os.path.join(DATASETS, dataset, "verify.py")
    spec = importlib.util.spec_from_file_location("verify_" + dataset, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tasks_of(dataset):
    incoming = os.path.join(DATASETS, dataset, "env", "incoming")
    tasks = [json.load(open(os.path.join(incoming, n), encoding="utf-8")) for n in os.listdir(incoming)]
    return sorted(tasks, key=lambda t: t["seq"])


def evaluate(dataset, threshold=None, validate=True):
    env = os.path.join(DATASETS, dataset, "env")
    labels = json.load(open(os.path.join(DATASETS, dataset, "hidden", "labels.json"), encoding="utf-8"))
    verifier = load_verifier(dataset)
    policy = TaskReusePolicy(dataset, env, threshold=threshold, validate=validate)
    stats = {"dataset": dataset, "tau": policy.threshold, "tasks": 0, "duplicates": 0, "hard_negatives": 0,
             "reused": 0, "reused_correct": 0, "reused_wrong": 0, "hn_reused": 0, "overhead_ms": 0.0}
    wrong = []
    for task in tasks_of(dataset):
        label = labels[task["tid"]]
        stats["tasks"] += 1
        stats["duplicates"] += bool(label["dup_of"])
        stats["hard_negatives"] += bool(label["hard_negative_of"])
        decision = policy.lookup(task)
        stats["overhead_ms"] += decision["overhead_s"] * 1000
        if decision["answer"] is not None:
            stats["reused"] += 1
            ok = all(passed for passed, _ in verifier.grade(task["tid"], decision["answer"]).values())
            stats["reused_correct" if ok else "reused_wrong"] += 1
            stats["hn_reused"] += bool(label["hard_negative_of"])
            if not ok:
                wrong.append((task["tid"], decision["match"], round(decision["similarity"], 3)))
            policy.add(task, decision["answer"]) if ok else None
        else:
            policy.add(task, label["answer"])   # simulated perfect agent, verified
    stats["recall"] = round(stats["reused_correct"] / stats["duplicates"], 3) if stats["duplicates"] else 0.0
    stats["precision"] = round(stats["reused_correct"] / stats["reused"], 3) if stats["reused"] else 1.0
    stats["overhead_ms"] = round(stats["overhead_ms"], 1)
    stats["calibration"] = policy.calibration
    return stats, wrong


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=ALL)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.sweep:
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        rows = []
        for dataset in args.datasets:
            for validate in (True, False):
                for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                    stats, _ = evaluate(dataset, threshold=tau, validate=validate)
                    stats.pop("calibration")
                    stats["validate"] = validate
                    rows.append(stats)
                    print("%-10s key=%d tau=%.1f reused=%2d correct=%2d wrong=%2d recall=%.2f" % (
                        dataset, validate, tau, stats["reused"], stats["reused_correct"],
                        stats["reused_wrong"], stats["recall"]))
        out = os.path.join(ROOT, "results", "threshold_sweep.csv")
        with open(out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", out)
        return
    for dataset in args.datasets:
        stats, wrong = evaluate(dataset)
        print("%-10s tau=%.2f %s dups=%2d reused=%2d correct=%2d wrong=%2d recall=%.2f precision=%.2f overhead=%.0fms" % (
            dataset, stats["tau"], stats["calibration"], stats["duplicates"], stats["reused"],
            stats["reused_correct"], stats["reused_wrong"], stats["recall"], stats["precision"], stats["overhead_ms"]))
        for item in wrong:
            print("    WRONG reuse:", item)


if __name__ == "__main__":
    main()
