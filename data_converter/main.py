#!/usr/bin/env python3

# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Unified converter: DeepScenario → NuPlan database format.

Usage:
    python data_converter/main.py --input /path/to/deepscenario_data
    python data_converter/main.py --input /data --output ./out/data --maps ./out/maps
    python data_converter/main.py --input /data --debug-sample 0 --log-level INFO
"""
import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional

import tqdm

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_converter.config.constants import PathConfig
from data_converter.config.settings import SETTINGS
from data_converter.pipeline import process_single_deepscenario_to_nuplan
from data_converter.summary import print_db_counts

logger = logging.getLogger(__name__)


def update_map_metadata(map_root: str) -> None:
    logger.info("=" * 80)
    logger.info("Updating map metadata...")
    logger.info("=" * 80)

    map_root_path = Path(map_root)
    metadata_file = map_root_path / f"{PathConfig.MAP_VERSION}.json"

    cities = []
    for city_dir in map_root_path.iterdir():
        if not city_dir.is_dir() or city_dir.name.startswith('.'):
            continue
        map_file = city_dir / PathConfig.MAP_VERSION / "map.gpkg"
        if map_file.exists():
            cities.append(city_dir.name)

    if not cities:
        logger.warning("No map files found, skipping metadata update")
        return

    metadata = {"map_version": PathConfig.MAP_VERSION}
    for city in sorted(cities):
        metadata[city] = {
            "version": PathConfig.MAP_VERSION,
            "map_path": f"{city}/{PathConfig.MAP_VERSION}/map.gpkg"
        }

    nuplan_locations = [
        "sg-one-north",
        "us-ma-boston",
        "us-nv-las-vegas-strip",
        "us-pa-pittsburgh-hazelwood"
    ]
    first_city = sorted(cities)[0]

    for loc in nuplan_locations:
        if loc not in metadata:
            metadata[loc] = {
                "version": PathConfig.MAP_VERSION,
                "map_path": f"{loc}/{PathConfig.MAP_VERSION}/map.gpkg"
            }
            stub_dir = map_root_path / loc / PathConfig.MAP_VERSION
            stub_dir.mkdir(parents=True, exist_ok=True)
            stub_file = stub_dir / "map.gpkg"
            if not stub_file.exists():
                relative_target = f"../../{first_city}/{PathConfig.MAP_VERSION}/map.gpkg"
                try:
                    stub_file.symlink_to(relative_target)
                except (OSError, FileExistsError):
                    pass

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Updated {metadata_file} with {len(cities)} cities:")
    for city in sorted(cities):
        logger.info(f"  - {city}")


def batch_convert(
    input_folder: str,
    output_root: str,
    map_root: str,
    episode_length_frames: int = 225,
    episode_stride_frames: int = 150,
    anchor_frame_index: Optional[int] = None,
    num_processes: Optional[int] = None,
    max_databases: Optional[int] = None,
    print_db_summary: bool = True
) -> None:
    """Convert all samples. print_db_summary: print the DB counts per city, disable if post-processing follows."""
    from data_converter.input_parsers.ds_data_source import DSDataSource

    logger.info("=" * 80)
    logger.info("Initializing DeepScenario data source...")
    logger.info("=" * 80)

    ds_config = DSDataSource.default_config()
    ds_config["episode_length"] = episode_length_frames
    ds_config["episode_delta"] = episode_stride_frames

    data_source = DSDataSource(input_folder, ds_config)
    total_samples = len(data_source)

    if total_samples == 0:
        logger.warning("No DeepScenario samples found!")
        return

    logger.info(f"Found {total_samples} DeepScenario samples")
    logger.info(f"Episode length: {episode_length_frames} frames, stride: {episode_stride_frames}")

    if num_processes is None:
        num_processes = min(cpu_count(), total_samples)

    logger.info(f"Converting with {num_processes} processes...")
    verbose = (num_processes == 1)

    args_list = [
        (idx, data_source, output_root, map_root, anchor_frame_index, verbose, max_databases)
        for idx in range(total_samples)
    ]

    Path(output_root).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("Starting conversion...")
    logger.info("=" * 80)

    with Pool(processes=num_processes) as pool:
        results = []
        total_dbs_created = 0
        for result in tqdm.tqdm(
            pool.imap_unordered(process_single_deepscenario_to_nuplan, args_list, chunksize=1),
            total=total_samples,
            desc="Converting samples",
            unit="sample"
        ):
            results.append(result)
            if result.startswith("✓"):
                match = re.search(r'Converted (\d+) episode', result)
                if match:
                    total_dbs_created += int(match.group(1))

            if max_databases is not None and total_dbs_created >= max_databases:
                tqdm.tqdm.write(f"\nReached max_databases limit ({max_databases}), stopping...")
                pool.terminate()
                break

            if not verbose and "✗" in result and "Could not generate route" not in result:
                tqdm.tqdm.write(result)

    # Summary
    success_count = sum(1 for r in results if r.startswith("✓"))
    skip_count = sum(1 for r in results if "Skipped" in r)
    error_count = len(results) - success_count - skip_count

    city_stats = defaultdict(int)
    for r in results:
        if "Skipped" in r:
            m = re.search(r'Skipped ([^/]+)/', r)
            if m:
                city_stats[m.group(1)] += 1

    print("\n" + "=" * 80)
    print(f"Conversion complete: {success_count} success, {skip_count} skipped, {error_count} errors")
    print("=" * 80)

    if print_db_summary:
        print_db_counts(output_root, city_stats)
        print("=" * 80 + "\n")

    if success_count > 0:
        update_map_metadata(map_root)


def debug_single(
    input_folder: str,
    output_root: str,
    map_root: str,
    sample_idx: int = 0,
    episode_length_frames: int = 225,
    episode_stride_frames: int = 150,
    anchor_frame_index: Optional[int] = None
) -> None:
    from data_converter.input_parsers.ds_data_source import DSDataSource

    ds_config = DSDataSource.default_config()
    ds_config["episode_length"] = episode_length_frames
    ds_config["episode_delta"] = episode_stride_frames

    data_source = DSDataSource(input_folder, ds_config)
    logger.info(f"Total samples: {len(data_source)}")

    if sample_idx >= len(data_source):
        logger.error(f"sample_idx {sample_idx} >= total {len(data_source)}")
        return

    logger.info(f"Processing sample {sample_idx} in DEBUG MODE")
    result = process_single_deepscenario_to_nuplan(
        (sample_idx, data_source, output_root, map_root, anchor_frame_index, True, None)
    )
    logger.info(f"Result: {result}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert DeepScenario data to NuPlan database format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="DeepScenario data root directory")
    parser.add_argument("--output", default="./output/data", help="Output directory for DB files")
    parser.add_argument("--maps", default="./output/maps", help="Output directory for map files")
    parser.add_argument("--num-processes", type=int, default=None, help="Number of parallel workers (default: auto)")
    parser.add_argument("--max-databases", type=int, default=None, help="Stop after creating N databases")
    parser.add_argument("--debug-sample", type=int, default=None, help="Run single sample in debug mode")
    parser.add_argument("--log-level", default="ERROR", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--no-postprocess", action="store_true", help="Skip post-processing corrections")
    return parser.parse_args()


def main():
    args = parse_args()

    # Apply CLI args to settings
    SETTINGS.input_folder = args.input
    SETTINGS.output_root = args.output
    SETTINGS.map_root = args.maps
    SETTINGS.num_processes = args.num_processes
    SETTINGS.max_databases = args.max_databases
    SETTINGS.debug_sample_index = args.debug_sample
    SETTINGS.log_level = args.log_level

    logging.basicConfig(
        level=getattr(logging, SETTINGS.log_level.upper(), logging.INFO),
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

    logger.info("=" * 80)
    logger.info("DeepScenario to NuPlan Converter")
    logger.info("=" * 80)
    logger.info(f"Input:  {SETTINGS.input_folder}")
    logger.info(f"Output: {SETTINGS.output_root}")
    logger.info(f"Maps:   {SETTINGS.map_root}")
    logger.info("=" * 80)

    if SETTINGS.debug_sample_index is not None:
        debug_single(
            input_folder=SETTINGS.input_folder,
            output_root=SETTINGS.output_root,
            map_root=SETTINGS.map_root,
            sample_idx=SETTINGS.debug_sample_index,
            episode_length_frames=SETTINGS.episode_length_frames,
            episode_stride_frames=SETTINGS.episode_stride_frames,
            anchor_frame_index=SETTINGS.anchor_frame_index
        )
    else:
        batch_convert(
            input_folder=SETTINGS.input_folder,
            output_root=SETTINGS.output_root,
            map_root=SETTINGS.map_root,
            episode_length_frames=SETTINGS.episode_length_frames,
            episode_stride_frames=SETTINGS.episode_stride_frames,
            anchor_frame_index=SETTINGS.anchor_frame_index,
            num_processes=SETTINGS.num_processes,
            max_databases=SETTINGS.max_databases,
            print_db_summary=args.no_postprocess
        )

        if not args.no_postprocess:
            from data_converter.postprocess import run_postprocess
            run_postprocess()


if __name__ == "__main__":
    main()
