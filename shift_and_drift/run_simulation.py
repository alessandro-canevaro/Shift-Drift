#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""nuPlan's run_simulation with the Shift & Drift configs on the Hydra search path.

Usage (from the repository root, or after `pip install -e .` from anywhere):
    python shift_and_drift/run_simulation.py +simulation=shift_and_drift_nonreactive planner=<your_planner>
    python -m shift_and_drift.run_simulation +simulation=shift_and_drift_nonreactive planner=<your_planner>

Extra config locations (e.g. the package or directory holding your planner config) can be given with
`hydra.searchpath=[pkg://my_project.config]`; they are searched first and the Shift & Drift and nuPlan config
packages are always appended (see DEFAULT_SEARCHPATH).
"""

import os
import sys
from pathlib import Path
from typing import List

# Required by nuPlan to use a scenario builder that is not the standard one
os.environ.setdefault("NUPLAN_SIMULATION_ALLOW_ANY_BUILDER", "1")

# Hydra changes the working directory to the output folder, so relative paths in these variables would break
PATH_ENV_VARS = [
    "SHIFT_DRIFT_DATA_ROOT",
    "SHIFT_DRIFT_MAPS_ROOT",
    "NUPLAN_DATA_ROOT",
    "NUPLAN_MAPS_ROOT",
    "NUPLAN_EXP_ROOT",
]

DEFAULT_SEARCHPATH = [
    "pkg://shift_and_drift.config.common",
    "pkg://shift_and_drift.config.simulation",
    "pkg://shift_and_drift.experiments",
    "pkg://nuplan.planning.script.config.common",
    "pkg://nuplan.planning.script.config.simulation",
    "pkg://nuplan.planning.script.experiments",
]


def merge_searchpath(argv: List[str]) -> List[str]:
    """Add DEFAULT_SEARCHPATH to any user supplied `hydra.searchpath=[...]` override."""
    user_paths: List[str] = []
    overrides: List[str] = []
    for arg in argv[1:]:
        if arg.startswith("hydra.searchpath="):
            entries = arg.split("=", 1)[1].strip().strip("[]").split(",")
            user_paths += [e.strip().strip("'\"") for e in entries if e.strip()]
        else:
            overrides.append(arg)

    paths = user_paths + [p for p in DEFAULT_SEARCHPATH if p not in user_paths]
    quoted = ",".join(f"'{p}'" for p in paths)
    # Placed first: Hydra rejects positional overrides that come after flags such as `--cfg`
    return [argv[0], f"hydra.searchpath=[{quoted}]"] + overrides


def make_env_paths_absolute() -> None:
    for name in PATH_ENV_VARS:
        value = os.environ.get(name)
        if value and "://" not in value:  # leave remote (e.g. s3://) paths alone
            os.environ[name] = os.path.abspath(os.path.expanduser(value))


def main() -> None:
    make_env_paths_absolute()
    sys.argv = merge_searchpath(sys.argv)

    from nuplan.planning.script.run_simulation import main as nuplan_main

    nuplan_main()


if __name__ == "__main__":
    # Allow running this file as a script without installing the package: make `shift_and_drift` importable,
    # also for the ray workers, which only inherit the PYTHONPATH environment variable.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if repo_root not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))
    main()
