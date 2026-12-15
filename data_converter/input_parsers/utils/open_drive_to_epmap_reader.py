# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from enum import IntEnum
from lxml import etree
import numpy as np
from typing import List, Tuple
import logging

from opendrive2lanelet.opendriveparser import parser, elements
from opendrive2lanelet.plane_elements.plane_group import ParametricLaneGroup
from opendrive2lanelet.converter import OpenDriveConverter
from opendrive2lanelet.utils import decode_road_section_lane_width_id

from bevad_sim.data_interface.episode_map import EpisodeMap
from bevad_sim.data_interface.data_types import BoundaryType, LaneType

logger = logging.getLogger(__name__)

ElevationRecords = List[elements.roadElevationProfile.ElevationRecord]


def load_map(map_file: str) -> elements.opendrive.OpenDrive:
    with open(map_file, "r") as file:
        return parser.parse_opendrive(etree.parse(file).getroot())


def is_forward(lane_id: int) -> bool:
    return lane_id < 0


def get_discretization_number(length: float, discretization: float) -> int:
    return int(max(3, np.ceil(length / discretization)))


def discretize_lane(
    parametric_lane_group: ParametricLaneGroup, s_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute left and right vertices at specified s_values
    """
    left_vertices = np.asarray(
        [parametric_lane_group.calc_border("inner", s_value)[0] for s_value in s_values]
    )
    right_vertices = np.asarray(
        [parametric_lane_group.calc_border("outer", s_value)[0] for s_value in s_values]
    )

    # opendrive2lanelet gives vertices of left lanes in reverse order
    _, _, lane_id, _ = decode_road_section_lane_width_id(parametric_lane_group.id_)
    return left_vertices, right_vertices


class DiscretizedRoad:
    def __init__(self, road: elements.road.Road) -> None:
        for superelevation in road.lateralProfile.superelevations:
            assert np.allclose(superelevation.polynomial_coefficients, 0), (
                "Superelevation is not implemented"
            )
        for shape in road.lateralProfile.shapes:
            assert np.allclose(shape.polynomial_coefficients, 0), (
                "Shape is not implemented"
            )

        self.id = road.id
        self.lane_sections: List[DiscretizedLaneSection] = []
        self.elevation_records = [
            elevation_tuple[0] for elevation_tuple in road.elevationProfile.elevations
        ]


class DiscretizedLaneSection:
    def __init__(self, lane_section: elements.roadLanes.LaneSection) -> None:
        self.id = lane_section.idx
        self.lanes: List[DiscretizedLane] = []


class DiscretizedLaneXY:
    def __init__(
        self,
        elevation_records: ElevationRecords,
        lane_section: elements.roadLanes.LaneSection,
        parametric_lane_group: ParametricLaneGroup,
        discretization: float,
    ) -> None:
        _, _, self.id, _ = decode_road_section_lane_width_id(parametric_lane_group.id_)

        lane_length = parametric_lane_group.length
        s_values = np.linspace(
            0, lane_length, num=get_discretization_number(lane_length, discretization)
        )
        self.left_vertices_xy, self.right_vertices_xy = discretize_lane(
            parametric_lane_group, s_values
        )


def compute_elevation(elevation_records: ElevationRecords, s_value: float) -> float:
    for elevation_record in reversed(elevation_records):
        if elevation_record.start_pos <= s_value:
            curr_elevation_record = elevation_record
            break
    ds = s_value - curr_elevation_record.start_pos
    a, b, c, d = curr_elevation_record.polynomial_coefficients
    elevation = a + b * ds + c * ds**2 + d * ds**3
    return elevation


def discretize_elevations(
    elevation_records: ElevationRecords, s_values: np.ndarray
) -> np.ndarray:
    """
    Compute elevation at specified s_values
    """
    return np.array(
        [compute_elevation(elevation_records, s_value) for s_value in s_values]
    )


class DiscretizedLane:
    def __init__(
        self,
        elevation_records: ElevationRecords,
        lane_section: elements.roadLanes.LaneSection,
        parametric_lane_group: ParametricLaneGroup,
        discretization: float,
    ) -> None:
        _, _, self.id, _ = decode_road_section_lane_width_id(parametric_lane_group.id_)

        lane_length = parametric_lane_group.length
        s_values = np.linspace(
            0, lane_length, num=get_discretization_number(lane_length, discretization)
        )
        left_vertices_xy, right_vertices_xy = discretize_lane(
            parametric_lane_group, s_values
        )
        elevations = discretize_elevations(
            elevation_records, s_values + lane_section.sPos
        )
        self.left_vertices = np.column_stack((left_vertices_xy, elevations))
        self.right_vertices = np.column_stack((right_vertices_xy, elevations))
        self.polygon = np.row_stack((self.left_vertices, self.right_vertices[::-1]))


def interpolate_line(line, n):
    ld = np.diff(line, axis=0)
    ll = np.linalg.norm(ld, axis=1)
    ls = np.sum(ll)

    xp = np.cumsum(np.concatenate((np.array([0]), ll)))

    nx = np.linspace(0, ls, n)

    res_x = np.interp(nx, xp, line[:, 0])
    res_y = np.interp(nx, xp, line[:, 1])

    res = np.stack((res_x, res_y), axis=1)
    return res


def load_from_file(map_file: str, discretization: float = 1.0) -> EpisodeMap:
    map = load_map(map_file)

    em_map = EpisodeMap.create_empty()
    lane_id = 0
    for road in map.roads:
        road_discretized = DiscretizedRoad(road)
        ref_border = OpenDriveConverter.create_reference_border(
            road.planView, road.lanes.laneOffsets
        )
        for lane_section in road.lanes.lane_sections:
            parametric_lane_groups = (
                OpenDriveConverter.lane_section_to_parametric_lanes(
                    lane_section, ref_border
                )
            )
            for parametric_lane_group in parametric_lane_groups:
                lane_discretized = DiscretizedLane(
                    road_discretized.elevation_records,
                    lane_section,
                    parametric_lane_group,
                    discretization,
                )

                leftb = lane_discretized.left_vertices
                rightb = lane_discretized.right_vertices

                if len(leftb) != len(rightb):
                    max_idx = max(len(leftb), len(rightb))
                    logger.warning("len(leftb) != len(rightb)")
                    leftb = interpolate_line(leftb, max_idx)
                    rightb = interpolate_line(rightb, max_idx)

                center_line = (leftb + rightb) * 0.5

                em_map.add_segment(
                    center_line,
                    leftb,
                    rightb,
                    LaneType.NORMAL,
                    BoundaryType.UNKNOWN,
                    BoundaryType.UNKNOWN,
                    lane_id,
                    100.0,
                )
                lane_id += 1

    return em_map
