"""Run the four configurations on the chosen datasets with the unmodified Spartacus harness.

    baseline   plain agent
    task       task-level reuse (policy.py) before the agent
    content    content-level reuse (content.py) on read_file / bash / grep outputs
    both       task + content

For each task: build a fresh working directory (INSTRUCTIONS.md, history.jsonl, db.json,
task.json and, for corpus datasets, the task's scenario files), consult the policy, run the
agent if needed, then grade answer.json with the dataset's own verify.py. With task reuse
on, an answer enters the index only after verify.py passed. Per-task metrics go to
results/<run>/<dataset>/<config>.jsonl; finished tasks are skipped on re-run, so an
interrupted run resumes where it stopped.

    python run_experiments.py --datasets tickets configs --configs baseline both --limit 5
    python run_experiments.py                      # everything (see DEFAULT_DATASETS)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import paths

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = paths.datasets_dir()
sys.path.insert(0, paths.spartacus_dir())

from spartacus import Harness, models, provider, tools  # noqa: E402

from content import ContentReuser  # noqa: E402
from policy import TaskReusePolicy, alnum  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}
DEFAULT_DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "revisions"]
PROMPT = ("Solve the request in task.json by following INSTRUCTIONS.md in this directory. "
          "Write the final answer to answer.json exactly as INSTRUCTIONS.md specifies.")
_print_lock = threading.Lock()
# Set when the API itself fails (billing, quota, outage). Every job then stops without
# recording the task, so results stay a clean prefix and a re-run resumes from there.
STOP = threading.Event()
API_FAILURE = ("HTTP 4", "HTTP 5", "unreachable")


def log(*parts):
    with _print_lock:
        print(*parts, flush=True)


def load_tasks(dataset):
    incoming = os.path.join(DATASETS, dataset, "env", "incoming")
    tasks = [json.load(open(os.path.join(incoming, n), encoding="utf-8")) for n in os.listdir(incoming)]
    return sorted(tasks, key=lambda t: t["seq"])


def build_workdir(dataset, task, workdir):
    """A fresh per-task directory holding exactly what the agent may see."""
    env = os.path.join(DATASETS, dataset, "env")
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), workdir)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    scenarios = os.path.join(env, "scenarios")
    if "scenario" in task and os.path.isdir(scenarios):
        match = [s for s in os.listdir(scenarios) if alnum(s) == alnum(task["scenario"])]
        if match:
            shutil.copytree(os.path.join(scenarios, match[0]), workdir, dirs_exist_ok=True)


def verify(dataset, tid, answer_path):
    done = subprocess.run([sys.executable, os.path.join(DATASETS, dataset, "verify.py"),
                           "--tid", tid, "--answer", answer_path], capture_output=True, text=True)
    return done.returncode == 0, (done.stdout + done.stderr).strip()[-400:]


def run_job(run, dataset, config, model, limit):
    use_task, use_content = CONFIGS[config]
    out_dir = os.path.join(ROOT, "results", run, dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, config + ".jsonl")
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            row = json.loads(line)
            done[row["tid"]] = row
    env = os.path.join(DATASETS, dataset, "env")
    policy = TaskReusePolicy(dataset, env) if use_task else None
    tasks = load_tasks(dataset)[:limit] if limit else load_tasks(dataset)
    for task in tasks:
        tid = task["tid"]
        if STOP.is_set():
            return
        if tid in done:     # resume: replay the index update, skip the work
            row = done[tid]
            if policy and row["passed"]:
                policy.add(task, row["answer"])
            continue
        workdir = os.path.join(ROOT, "work", run, dataset, config, tid)
        build_workdir(dataset, task, workdir)
        answer_path = os.path.join(workdir, "answer.json")
        row = {"tid": tid, "seq": task["seq"], "dataset": dataset, "config": config, "model": model,
               "reused": False, "match": None, "similarity": None, "requests": 0, "tool_calls": 0,
               "input_tokens": 0, "output_tokens": 0, "policy_overhead_s": 0.0, "content_overhead_s": 0.0,
               "content": None, "error": None}
        start = time.perf_counter()
        decision = policy.lookup(task) if policy else None
        if decision:
            row["policy_overhead_s"] = decision["overhead_s"]
        if decision and decision["answer"] is not None:
            with open(answer_path, "w", encoding="utf-8") as handle:
                json.dump(decision["answer"], handle)
            row.update(reused=True, match=decision["match"], similarity=decision["similarity"])
        else:
            counter = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

            def on_event(kind, payload, counter=counter):
                if kind == "assistant":
                    counter["requests"] += 1
                    usage = payload.get("usage") or {}
                    counter["input_tokens"] += usage.get("input", 0)
                    counter["output_tokens"] += usage.get("output", 0)
                elif kind == "tool_start":
                    counter["tool_calls"] += 1

            reuser = ContentReuser() if use_content else None
            extra = reuser.wrap(tools.core_tools(workdir)) if reuser else None
            try:
                agent = Harness(workdir, model=model, extra_tools=extra, on_event=on_event)
                if reuser:
                    reuser.bind(agent.messages)
                agent.run(PROMPT)
            except Exception as error:  # a failed run is a failed task, not a crashed experiment
                row["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
                if any(marker in str(error) for marker in API_FAILURE):
                    STOP.set()
                    log("STOPPING: API failure on %s/%s %s: %s" % (dataset, config, tid, row["error"]))
                    return
            row.update(counter)
            if reuser:
                row["content_overhead_s"] = reuser.stats["overhead_s"]
                row["content"] = {k: v for k, v in reuser.stats.items() if k != "overhead_s"}
        row["time_s"] = time.perf_counter() - start
        row["passed"], row["verify_output"] = verify(dataset, tid, answer_path)
        try:
            row["answer"] = json.load(open(answer_path, encoding="utf-8"))
        except (OSError, ValueError):
            row["answer"] = None
        if policy and row["passed"]:
            policy.add(task, row["answer"])     # index only verified answers
        with open(out_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        log("%-9s %-8s %s seq=%-3d %s %s req=%-3d tools=%-3d in_tok=%-7d %.1fs%s" % (
            dataset, config, tid, task["seq"], "PASS" if row["passed"] else "FAIL",
            "REUSED" if row["reused"] else "agent ", row["requests"], row["tool_calls"], row["input_tokens"],
            row["time_s"], "  ERROR " + row["error"] if row["error"] else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--run", default="main", help="results/<run>/ subdirectory")
    parser.add_argument("--limit", type=int, default=0, help="first N tasks per dataset (0 = all)")
    parser.add_argument("--workers", type=int, default=4, help="(dataset, config) jobs run in parallel")
    args = parser.parse_args()
    # Spartacus loads its key file lazily, which races when the first calls come from
    # several threads at once; touching it once here, single-threaded, avoids that.
    provider.api_key(models.resolve(args.model)[1])
    jobs = [(d, c) for d in args.datasets for c in args.configs]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, args.run, d, c, args.model, args.limit) for d, c in jobs]
        for future in futures:
            future.result()
    if STOP.is_set():
        sys.exit("stopped on an API failure; fix it and re-run the same command to resume")


if __name__ == "__main__":
    main()
