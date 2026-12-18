"""Where the provided datasets and the Spartacus harness live.

Set A2_DATASETS (the `assignment2/datasets` folder) or SPARTACUS_HOME (the folder holding the
`spartacus` package) to point anywhere. Otherwise the folder beside this repository is used,
under its `git clone` name or its GitHub-ZIP name (`...-main`).
"""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(ROOT)


def _find(env_var, names, inner, marker):
    candidates = [os.environ.get(env_var)] if os.environ.get(env_var) else []
    candidates += [os.path.join(PARENT, name, inner) for name in names]
    for path in candidates:
        if os.path.exists(os.path.join(path, marker)):
            return os.path.abspath(path)
    raise SystemExit("cannot find %s; set %s (looked in: %s)" % (marker, env_var, ", ".join(candidates)))


def datasets_dir():
    return _find("A2_DATASETS", ("Assignment2_COMP_580", "Assignment2_COMP_580-main"),
                 os.path.join("assignment2", "datasets"), "common.py")


def spartacus_dir():
    return _find("SPARTACUS_HOME", ("Spartacus", "Spartacus-main"), "", os.path.join("spartacus", "harness.py"))
