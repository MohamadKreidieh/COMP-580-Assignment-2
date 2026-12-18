# MinHash for efficient agent trajectories (COMP 480/580, Assignment 2)

The three graded files:

| file | what it does |
|---|---|
| `minhash.py` | word 3-shingles, 128 hash functions (BLAKE2b base hash + multiply-shift permutations), MinHash signatures, banded LSH index |
| `policy.py` | task-level reuse: LSH retrieval -> dataset validation key -> Jaccard >= tau (calibrated from history only) -> candidates must agree; abstains on anything it cannot validate |
| `content.py` | content-level reuse: near-duplicate tool outputs are sent as `[reuse] = result #k except these lines` plus an exact, round-trip-checked diff |

Support scripts: `run_experiments.py` (the 4 configurations with the unmodified Spartacus harness),
`offline_task_eval.py` / `offline_content_eval.py` (LLM-free evaluation and threshold sweeps),
`make_report.py` (tables and plots), `paths.py` (locates the provided folders). The report is
`REPORT.pdf` (source: `REPORT.md`).

## Layout

Clone this repository next to the two provided ones (either the `git clone` names or the
GitHub-ZIP `-main` names work):

```
<any folder>/
  Assignment2_COMP_580/   # provided datasets + verifiers (unchanged)
  Spartacus/              # provided harness (unchanged)
  <this repository>/
```

Elsewhere, set `A2_DATASETS` to the `assignment2/datasets` folder and `SPARTACUS_HOME` to the folder
that holds the `spartacus` package.

## Setup

```sh
pip install -r requirements.txt          # numpy, matplotlib
```

Put a Gemini key in `~/.config/spartacus/env` (`GEMINI_API_KEY=...`) or in the environment.

Run on Linux or macOS (on Windows, use WSL). Spartacus's `bash` tool goes through `cmd.exe` on
Windows, which drops multi-line commands and breaks `/` glob patterns, and the agent then loops
to its 120-turn limit.

## Reproduce

```sh
python offline_task_eval.py                       # task-level precision/recall per dataset (no LLM)
python offline_task_eval.py --sweep               # threshold sweep -> results/threshold_sweep.csv
python offline_content_eval.py                    # content-level savings per corpus dataset (no LLM)
python run_experiments.py --run main --limit 20   # 8 datasets x 4 configs, gemini-3.5-flash-lite (resumable)
python make_report.py --run main --limit 20       # results/main/summary.md + results/main/plots/*.png
```

`--limit 0` runs every task. `--datasets` and `--configs` select a subset.

Seeds: MinHash permutations are drawn from `numpy.random.default_rng(580)`, and the datasets are fixed.
`hidden/` is read only by `verify.py` and by the offline evaluation scripts (for scoring), never by
`policy.py` or `content.py`.
