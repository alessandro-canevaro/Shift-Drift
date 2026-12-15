# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConversionSettings:
    # Input/Output Paths
    input_folder: str = ""
    output_root: str = "./output/data"
    map_root: str = "./output/maps"

    # Episode Configuration
    episode_length_frames: int = 225
    episode_stride_frames: int = 150

    # Temporal Alignment
    anchor_frame_index: Optional[int] = 60

    # Performance
    num_processes: Optional[int] = None
    max_databases: Optional[int] = None

    # Coordinate System
    coordinate_offset: tuple = field(default_factory=lambda: (0.0, 0.0))

    # Debug
    debug_sample_index: Optional[int] = None
    log_level: str = "ERROR"


SETTINGS = ConversionSettings()
