# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from pathlib import Path
from typing import Mapping, Optional


def print_db_counts(output_root: str, skipped_by_city: Optional[Mapping[str, int]] = None) -> None:
    """Print the number of .db files per city folder in output_root (printed, so independent of the log level)."""
    output_path = Path(output_root)
    if not output_path.exists():
        return

    total_dbs = 0
    for city_dir in sorted(output_path.iterdir()):
        if city_dir.is_dir() and not city_dir.name.startswith('.'):
            db_count = len(list(city_dir.glob('*.db')))
            total_dbs += db_count
            skipped = f" (skipped {skipped_by_city[city_dir.name]})" if skipped_by_city is not None else ""
            print(f"  {city_dir.name}: {db_count} DBs{skipped}")
    print(f"  Total: {total_dbs} DBs")
