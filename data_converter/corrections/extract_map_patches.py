#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Create the map patches in corrections/maps/ from the final maps of the benchmark.

A patch holds only what the post-processing changes in the converter's output (see data_converter/postprocess.py):
the connectivity tables, the speed limit of each lane, and checksums of the tables that must be unchanged.
This script is only needed to (re)create the patches, not to convert the data.

Usage:
    python data_converter/corrections/extract_map_patches.py --maps /path/to/final/maps
"""

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from data_converter.postprocess import (  # noqa: E402
    CHECKSUM_TABLE,
    CONNECTIVITY_TABLES,
    MAP_PATCHES_DIR,
    SPEED_LIMIT_COLUMN,
    SEQUENCE_PATCH_TABLE,
    SPEED_LIMIT_PATCH_TABLE,
    SPEED_LIMIT_TABLE,
    compute_unchanged_checksums,
)

# Locations of the benchmark data (the other maps in the maps folder are placeholders)
BENCHMARK_CITIES = ["Fabulous_Sindelfingen", "Great_Munich", "Stunning_Stuttgart", "Vibrant_Berlin", "Visionary_SanFrancisco"]


def extract_patch(final_map: Path, patch_path: Path) -> None:
    patch_path.unlink(missing_ok=True)
    conn = sqlite3.connect(str(patch_path))
    conn.execute("ATTACH DATABASE ? AS final", (str(final_map),))

    for table in CONNECTIVITY_TABLES:
        conn.execute(f'CREATE TABLE "{table}" AS SELECT * FROM final."{table}"')
    conn.execute(
        f"CREATE TABLE {SPEED_LIMIT_PATCH_TABLE} AS SELECT fid, {SPEED_LIMIT_COLUMN} FROM final.{SPEED_LIMIT_TABLE}"
    )

    names = ", ".join(f"'{t}'" for t in CONNECTIVITY_TABLES)
    conn.execute(f"CREATE TABLE {SEQUENCE_PATCH_TABLE} AS SELECT name, seq FROM final.sqlite_sequence WHERE name IN ({names})")

    conn.execute(f"CREATE TABLE {CHECKSUM_TABLE} (name TEXT PRIMARY KEY, checksum TEXT)")
    conn.executemany(
        f"INSERT INTO {CHECKSUM_TABLE} VALUES (?, ?)", compute_unchanged_checksums(conn, schema="final").items()
    )
    conn.commit()
    conn.execute("DETACH DATABASE final")
    conn.execute("VACUUM")
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the map patches from the final maps")
    parser.add_argument("--maps", required=True, help="Maps folder of the final benchmark: <maps>/<city>/1.0.0/map.gpkg")
    parser.add_argument("--cities", nargs="+", default=BENCHMARK_CITIES, help="Locations with data, default: all of them")
    args = parser.parse_args()

    for city in args.cities:
        final_map = Path(args.maps) / city / "1.0.0" / "map.gpkg"
        patch_path = MAP_PATCHES_DIR / f"{city}.sqlite"
        extract_patch(final_map, patch_path)
        print(f"{city}: {patch_path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
