#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Read and summarize NuPlan evaluation results from parquet files.

Usage:
    python scripts/read_results.py /path/to/checkpoint_folder
    python scripts/read_results.py /path/to/checkpoint_folder -o results.txt
"""

from __future__ import annotations

import argparse
import glob
import os
from datetime import datetime

import pandas as pd

METRIC_COLS = [
    "score",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_comfortable",
    "ego_is_making_progress",
    "ego_progress_along_expert_route",
    "no_ego_at_fault_collisions",
    "speed_limit_compliance",
    "time_to_collision_within_bound",
]


def read_results(checkpoint_folder: str) -> tuple[pd.Series, pd.Series]:
    aggregator_dir = os.path.join(checkpoint_folder, "aggregator_metric")
    if not os.path.exists(aggregator_dir):
        raise FileNotFoundError(f"aggregator_metric folder not found in {checkpoint_folder}")

    parquet_files = glob.glob(os.path.join(aggregator_dir, "*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {aggregator_dir}")

    df = pd.read_parquet(parquet_files[0])

    df_scenarios = df[df["log_name"].notna()]
    df_overall = df[df["scenario"] == "final_score"]
    df_clean = pd.concat([df_scenarios, df_overall], ignore_index=True)

    mean_scores = df_clean[METRIC_COLS].mean() * 100
    scenario_scores = df_scenarios.groupby("scenario_type")["score"].mean() * 100

    return mean_scores, scenario_scores


def main():
    parser = argparse.ArgumentParser(description="Read NuPlan evaluation results")
    parser.add_argument("checkpoint_folder", help="Path to checkpoint folder with aggregator_metric subfolder")
    parser.add_argument("-o", "--output-file", help="Append results to this file")
    args = parser.parse_args()

    mean_scores, scenario_scores = read_results(args.checkpoint_folder)

    print("Per-metric mean scores (%):")
    for metric, score in mean_scores.items():
        print(f"  {metric:45s} {score:6.2f}")

    print(f"\nScore by scenario type (%):")
    for scenario, score in scenario_scores.items():
        print(f"  {scenario:45s} {score:6.2f}")

    if args.output_file:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(args.output_file, "a") as f:
            f.write(f"\n{'=' * 80}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Path: {args.checkpoint_folder}\n")
            f.write(f"{'=' * 80}\n")
            f.write("Per-metric mean scores (%):\n")
            for metric, score in mean_scores.items():
                f.write(f"  {metric}: {score:.4f}\n")
            f.write("\nScore by scenario type (%):\n")
            for scenario, score in scenario_scores.items():
                f.write(f"  {scenario}: {score:.4f}\n")
            f.write(f"{'=' * 80}\n\n")
        print(f"\nResults appended to: {args.output_file}")


if __name__ == "__main__":
    main()
