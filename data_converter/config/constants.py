# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class FrequencyConfig:
    SOURCE_HZ: float = 12.5
    TARGET_HZ: float = 20.0
    TARGET_FRAME_DURATION_S: float = 0.05


@dataclass(frozen=True)
class PathConfig:
    MAP_VERSION: str = "1.0.0"


@dataclass(frozen=True)
class ConversionConstants:
    MIN_EGO_VELOCITY_MS: float = 1.0
    STATIC_OBJECT_THRESHOLD_MS: float = 0.1
    MICROSECONDS_PER_SECOND: int = 1_000_000
    TOKEN_SIZE_BYTES: int = 8
    DEFAULT_TIMESTAMP_BASE: int = 1704067200
    LANE_MATCH_DISTANCE_M: float = 1.0
    NUPLAN_REQUIRED_SCENES: int = 5
    AGENT_VALIDITY_THRESHOLD: float = 0.5
    GPS_ORIGIN_DEFAULT: tuple = (0.0, 105.0)
    UTM_ZONE_EPSG: int = 32648
    # Roadblock selection tuning parameters
    LANE_PROXIMITY_TOLERANCE_M: float = 2.0  # Distance tolerance for regular lanes
    CONNECTOR_PROXIMITY_TOLERANCE_M: float = 3.0  # Distance tolerance for lane connectors (intersections)
    LANE_OVERLAP_THRESHOLD: float = 0.7  # Pose-sharing ratio to consider lanes overlapping (70%)


CITY_ABBREVIATIONS: Dict[str, str] = {
    'Great_Munich': 'GM',
    'sg-one-north': 'SON',
    'us-ma-boston': 'BOS',
    'us-nv-las-vegas-strip': 'LV',
    'us-pa-pittsburgh-hazelwood': 'PIT',
    "Vibrant_Berlin": "VB",
}


def get_city_abbreviation(city_name: str) -> str:
    """Get city abbreviation from full city name.
    
    Args:
        city_name: Full city name (e.g., 'us-ma-boston')
        
    Returns:
        City abbreviation (e.g., 'UMB')
    """
    if city_name in CITY_ABBREVIATIONS:
        return CITY_ABBREVIATIONS[city_name]
    parts = city_name.replace('-', '_').split('_')
    return ''.join(p[0].upper() for p in parts if p)


CATEGORY_MAPPING: Dict[int, str] = {
    1: "generic_object",  # UNKNOWN
    2: "vehicle",         # VEHICLE
    3: "vehicle",         # LARGE_VEHICLE
    4: "bicycle",         # CYCLIST
    5: "bicycle",         # MOTORCYCLIST
    6: "pedestrian",      # PEDESTRIAN
    7: "generic_object",  # ANIMAL
    8: "generic_object",  # BACKGROUND
    9: "generic_object",  # STATIC
    10: "generic_object", # CONSTRUCTION
    11: "generic_object", # BARRIER
    12: "generic_object", # TRAFFIC_CONE
}
