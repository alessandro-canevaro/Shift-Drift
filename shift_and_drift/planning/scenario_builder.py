# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Union

from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping


def find_db_files(db_root: str) -> List[str]:
    """Recursively find all non-empty .db files below db_root (the converter writes <root>/<city>/*.db)."""
    db_files = []
    for root, _, files in os.walk(db_root):
        for name in files:
            path = Path(root) / name
            if name.endswith(".db") and path.stat().st_size > 0:
                db_files.append(str(path))
    return sorted(db_files)


class ShiftAndDriftScenarioBuilder(NuPlanScenarioBuilder):
    """NuPlanScenarioBuilder that also finds the log databases in subfolders of data_root.

    nuPlan only lists the .db files directly inside data_root, whereas the data converter writes one subfolder per city.
    The constructor signature must stay identical to the parent's, since nuPlan re-creates the builder from it on the workers.
    """

    def __init__(
        self,
        data_root: str,
        map_root: str,
        sensor_root: str,
        db_files: Optional[Union[List[str], str]],
        map_version: str,
        include_cameras: bool = False,
        max_workers: Optional[int] = None,
        verbose: bool = True,
        scenario_mapping: Optional[ScenarioMapping] = None,
        vehicle_parameters: Optional[VehicleParameters] = None,
    ):
        if db_files is None:
            db_files = find_db_files(data_root)
            if not db_files:
                raise FileNotFoundError(f"No .db files found below data_root '{data_root}'")
        super().__init__(
            data_root,
            map_root,
            sensor_root,
            db_files,
            map_version,
            include_cameras,
            max_workers,
            verbose,
            scenario_mapping,
            vehicle_parameters,
        )
