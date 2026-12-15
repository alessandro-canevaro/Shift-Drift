#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Post-processing script to reproduce Shift&Drift from raw conversion output.

Applies three corrections:
1. Removes scenarios that were filtered out during manual curation
2. Patches roadblock_ids in scene tables where route computation differs
3. Patches the speed limits and the connectivity (lane connectors) of the maps with manually corrected versions

Usage:
    python -m data_converter.postprocess [--dry-run]
"""

import argparse
import hashlib
import json
import logging
import sqlite3
from pathlib import Path

from data_converter.config.settings import SETTINGS
from data_converter.summary import print_db_counts

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

CORRECTIONS_DIR = Path(__file__).parent / "corrections"
CORRECTIONS_FILE = CORRECTIONS_DIR / "corrections.json"
MAP_PATCHES_DIR = CORRECTIONS_DIR / "maps"

# Map corrections: the generated map.gpkg is patched, not replaced. The patch of a map (maps/<city>.sqlite, created by
# corrections/extract_map_patches.py from the final maps) holds only the following parts, everything else is left as generated.
SPEED_LIMIT_TABLE = "lanes_polygons"  # only its speed_limit_mps column, stored in the patch as lane_speed_limits
SPEED_LIMIT_COLUMN = "speed_limit_mps"
CONNECTIVITY_TABLES = [
    "lane_connectors",
    "lane_group_connectors",
    "road_segments",
    "baseline_paths",
    "gen_lane_connectors_scaled_width_polygons",
    "boundaries",  # the lanes' own boundaries are unchanged, the corrections only add those of lane group connectors
]
# The patched tables refer to these, so the generated map must be identical to the one the patch was made from.
# The patch stores a checksum of each of them.
UNCHANGED_TABLES = ["lanes_polygons", "lane_groups_polygons", "intersections"]
CHECKSUM_TABLE = "unchanged_checksums"
SPEED_LIMIT_PATCH_TABLE = "lane_speed_limits"
SEQUENCE_PATCH_TABLE = "sequences"  # autoincrement counters (sqlite_sequence) of the connectivity tables


def load_corrections() -> dict:
    with open(CORRECTIONS_FILE) as f:
        return json.load(f)


def find_db_file(output_root: Path, key: str) -> Path | None:
    """Find the actual DB file matching a correction key.

    Keys are '{city}/{abbrev}_{hash}_{frameIdx}.db' (no globalIdx).
    Actual files are '{abbrev}_{hash}_{frameIdx}_{globalIdx}.db'.
    """
    city, base = key.split("/", 1)
    stem = base.replace(".db", "")  # e.g. FS_10debc_10050
    city_dir = output_root / city
    if not city_dir.is_dir():
        return None
    for f in city_dir.iterdir():
        if f.suffix == ".db" and f.stem.startswith(stem + "_"):
            return f
    return None


def delete_scenarios(output_root: Path, to_delete: list[str], dry_run: bool) -> int:
    deleted = 0
    for key in to_delete:
        db_path = find_db_file(output_root, key)
        if db_path and db_path.exists():
            if dry_run:
                logger.info(f"  [dry-run] Would delete: {db_path.name}")
            else:
                db_path.unlink()
            deleted += 1
    return deleted


def patch_roadblocks(output_root: Path, patches: dict[str, str], dry_run: bool) -> tuple[int, int]:
    patched = 0
    skipped = 0
    for key, target_roadblocks in patches.items():
        db_path = find_db_file(output_root, key)
        if not db_path or not db_path.exists():
            skipped += 1
            continue

        if dry_run:
            logger.debug(f"  [dry-run] Would patch: {db_path.name}")
            patched += 1
            continue

        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "UPDATE scene SET roadblock_ids = ?",
                (target_roadblocks,)
            )
            conn.commit()
            patched += 1
        except Exception as e:
            logger.warning(f"  Failed to patch {db_path.name}: {e}")
            skipped += 1
        finally:
            conn.close()
    return patched, skipped


def _columns(conn: sqlite3.Connection, schema: str, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f'PRAGMA {schema}.table_info("{table}")')]


def _checksum(conn: sqlite3.Connection, query: str) -> str:
    digest = hashlib.sha256()
    for row in conn.execute(query):
        digest.update(repr(row).encode())
    return digest.hexdigest()


def compute_unchanged_checksums(conn: sqlite3.Connection, schema: str = "main") -> dict[str, str]:
    """Checksums of the parts of a map that the patched tables refer to, and that therefore must not differ."""
    checksums = {}
    for table in UNCHANGED_TABLES:
        cols = ", ".join(f'"{c}"' for c in _columns(conn, schema, table) if c != SPEED_LIMIT_COLUMN)
        checksums[table] = _checksum(conn, f'SELECT {cols} FROM {schema}."{table}" ORDER BY fid')

    # Only the boundaries used by lanes and lane groups, the other ones belong to the connectors
    used = f"""SELECT left_boundary_fid FROM {schema}.lanes_polygons UNION SELECT right_boundary_fid FROM {schema}.lanes_polygons
               UNION SELECT left_boundary_fid FROM {schema}.lane_groups_polygons
               UNION SELECT right_boundary_fid FROM {schema}.lane_groups_polygons"""
    checksums["boundaries"] = _checksum(conn, f"SELECT * FROM {schema}.boundaries WHERE fid IN ({used}) ORDER BY fid")
    return checksums


def _rebuild_rtree(conn: sqlite3.Connection, table: str) -> None:
    """Rebuild the R-tree index of a table (if it has one) from its geometries, like the converter does."""
    rtree = f"rtree_{table}_geom"
    if not conn.execute("SELECT 1 FROM main.sqlite_master WHERE name = ?", (rtree,)).fetchone():
        return

    from data_converter.output_generators.map.geometry_utils import SpatialBoundsCalculator

    extract_bbox = SpatialBoundsCalculator(conn).extract_bbox
    conn.execute(f'DELETE FROM main."{rtree}"')
    for fid, geom in conn.execute(f'SELECT fid, geom FROM main."{table}" WHERE geom IS NOT NULL').fetchall():
        bbox = extract_bbox(geom)
        if bbox:
            minx, miny, maxx, maxy = bbox
            conn.execute(
                f'INSERT INTO main."{rtree}" (id, minx, maxx, miny, maxy) VALUES (?, ?, ?, ?, ?)',
                (fid, minx, maxx, miny, maxy),
            )


def _copy_table(conn: sqlite3.Connection, table: str) -> None:
    """Replace the content of a table (and its R-tree index) by the one of the patch."""
    cols = ", ".join(f'"{c}"' for c in _columns(conn, "main", table))
    if set(_columns(conn, "main", table)) != set(_columns(conn, "corr", table)):
        raise ValueError(f"columns of {table} differ from the patch")

    conn.execute(f'DELETE FROM main."{table}"')
    conn.execute(f'INSERT INTO main."{table}" ({cols}) SELECT {cols} FROM corr."{table}"')
    _rebuild_rtree(conn, table)
    conn.execute(
        f'UPDATE main.gpkg_ogr_contents SET feature_count = (SELECT COUNT(*) FROM main."{table}") WHERE table_name = ?',
        (table,),
    )


def patch_map(target_path: Path, patch_path: Path, dry_run: bool) -> None:
    """Patch the speed limits and connectivity of a generated map.

    :raises ValueError: if the generated map differs from the one the patch was made from, the map is left untouched.
    """
    conn = sqlite3.connect(str(target_path))
    try:
        conn.execute("ATTACH DATABASE ? AS corr", (str(patch_path),))

        expected = dict(conn.execute(f"SELECT name, checksum FROM corr.{CHECKSUM_TABLE}"))
        actual = compute_unchanged_checksums(conn)
        mismatch = [name for name in expected if expected[name] != actual.get(name)]
        if mismatch:
            raise ValueError(
                f"Cannot patch {target_path}: {', '.join(mismatch)} differ from the map the patch {patch_path.name} was made from"
            )
        if dry_run:
            return

        with conn:  # one transaction, rolled back on error
            conn.execute(
                f"""UPDATE main.{SPEED_LIMIT_TABLE} SET {SPEED_LIMIT_COLUMN} =
                        (SELECT p.{SPEED_LIMIT_COLUMN} FROM corr.{SPEED_LIMIT_PATCH_TABLE} p
                         WHERE p.fid = main.{SPEED_LIMIT_TABLE}.fid)"""
            )
            for table in CONNECTIVITY_TABLES:
                _copy_table(conn, table)
            conn.execute(
                f"""UPDATE main.sqlite_sequence SET seq =
                        (SELECT s.seq FROM corr.{SEQUENCE_PATCH_TABLE} s WHERE s.name = main.sqlite_sequence.name)
                    WHERE name IN (SELECT name FROM corr.{SEQUENCE_PATCH_TABLE})"""
            )
    finally:
        conn.close()


def patch_maps(map_root: Path, dry_run: bool) -> int:
    """Patch all maps that have a patch.

    :return: Number of patched maps.
    """
    patched = 0
    for patch_path in sorted(MAP_PATCHES_DIR.glob("*.sqlite")):
        city = patch_path.stem
        target_path = map_root / city / "1.0.0" / "map.gpkg"
        if not target_path.exists():
            logger.warning(f"  Map not found: {target_path}")
            continue
        patch_map(target_path, patch_path, dry_run)
        if dry_run:
            logger.info(f"  [dry-run] Would patch: {target_path}")
        patched += 1
    return patched


def run_postprocess(dry_run: bool = False) -> None:
    """Apply all post-processing corrections. Can be called programmatically."""
    output_root = Path(SETTINGS.output_root)
    map_root = Path(SETTINGS.map_root)

    if not CORRECTIONS_FILE.exists():
        logger.error(f"Corrections file not found: {CORRECTIONS_FILE}")
        return

    corrections = load_corrections()
    logger.info(f"Loaded corrections: {corrections['version']}")

    if dry_run:
        logger.info("DRY RUN — no changes will be made")

    # 0. Remove empty/corrupt DB files (stale leftovers from interrupted runs)
    logger.info(f"\n{'='*60}")
    logger.info(f"Step 0: Removing empty DB files...")
    logger.info(f"{'='*60}")
    empty_removed = 0
    for db_file in output_root.rglob("*.db"):
        if db_file.stat().st_size == 0:
            if dry_run:
                logger.info(f"  [dry-run] Would remove empty: {db_file.name}")
            else:
                db_file.unlink()
            empty_removed += 1
    logger.info(f"  Removed: {empty_removed} empty files")

    # 1. Delete extra scenarios
    to_delete = corrections["scenarios"]["delete"]
    logger.info(f"\n{'='*60}")
    logger.info(f"Step 1: Deleting {len(to_delete)} extra scenarios...")
    logger.info(f"{'='*60}")
    deleted = delete_scenarios(output_root, to_delete, dry_run)
    logger.info(f"  Deleted: {deleted}/{len(to_delete)}")

    # 2. Patch roadblock_ids
    patches = corrections["scenarios"]["roadblock_patches"]
    logger.info(f"\n{'='*60}")
    logger.info(f"Step 2: Patching roadblock_ids in {len(patches)} scenarios...")
    logger.info(f"{'='*60}")
    patched, skipped = patch_roadblocks(output_root, patches, dry_run)
    logger.info(f"  Patched: {patched}, Skipped: {skipped}")

    # 3. Replace maps
    logger.info(f"\n{'='*60}")
    logger.info(f"Step 3: Patching speed limits and connectivity of the maps...")
    logger.info(f"{'='*60}")
    patched_maps = patch_maps(map_root, dry_run)
    logger.info(f"  Patched: {patched_maps} maps")

    # Final summary, printed so that it is shown regardless of the log level
    verb = "would be" if dry_run else "were"
    print("\n" + "=" * 80)
    print(f"Post-processing complete{' (DRY RUN, nothing changed)' if dry_run else ''}:")
    print(f"  {empty_removed} empty DB files {verb} removed, {deleted} extra scenarios {verb} deleted,")
    print(f"  {patched} roadblock patches {verb} applied ({skipped} skipped),")
    print(f"  speed limits and connectivity of {patched_maps} maps {verb} patched")
    if not dry_run:
        print("Final dataset:")
        print_db_counts(str(output_root))
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Apply post-processing corrections")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes")
    args = parser.parse_args()
    run_postprocess(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
