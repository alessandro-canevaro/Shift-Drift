# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Lane connectivity populator for NuPlan map.

Creates lane_connectors and lane_group_connectors for all successor relationships
between regular (non-intersection) lanes. This is critical for NuPlan's map API:
- NuPlanLane.outgoing_edges queries: lane_connectors WHERE exit_lane_fid == lane.id
- NuPlanRoadBlock.outgoing_edges queries: lane_group_connectors WHERE from_lane_group_fid == roadblock.id

Without these entries, lane/roadblock graph traversal fails and planners
(e.g. PLUTO) cannot build reference lines from routes.

NuPlan naming convention:
  exit_lane_fid  = the lane you EXIT FROM  = source / predecessor
  entry_lane_fid = the lane you ENTER INTO = destination / successor
"""

import sqlite3
import logging
import numpy as np
from typing import Dict, Set

from bevad_sim.data_interface.episode_map import EpisodeMap
from ..geometry_utils import MapGeometryEncoder

logger = logging.getLogger(__name__)


class ConnectivityPopulator:
    """Creates lane_connectors and lane_group_connectors for non-intersection lane succession."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        episode_map: EpisodeMap,
        lane_idx_to_fid: Dict[int, int],
        lane_id_to_roadblock_fid: Dict[int, int],
        converted_lane_fids: Set[int],
        geometry_encoder: MapGeometryEncoder,
    ):
        """Initialize connectivity populator.

        Args:
            conn: SQLite database connection
            episode_map: Source map data with lane_infos containing successor/predecessor info
            lane_idx_to_fid: Mapping from lane index to database fid
            lane_id_to_roadblock_fid: Mapping from lane fid to its parent roadblock fid
            converted_lane_fids: Set of lane fids that were converted to intersection lane_connectors
            geometry_encoder: Geometry encoding utility for WKB output
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.episode_map = episode_map
        self.lane_idx_to_fid = lane_idx_to_fid
        self.lane_id_to_roadblock_fid = lane_id_to_roadblock_fid
        self.converted_lane_fids = converted_lane_fids
        self.geo = geometry_encoder

    def populate(self):
        """Create connectors for all successor relationships between regular lanes.

        For each lane that is still in lanes_polygons (not converted to intersection
        connector) and has successors that are also in lanes_polygons, creates:
        - A lane_connector linking exit_lane_fid (source) → entry_lane_fid (destination)
        - A lane_group_connector linking the corresponding roadblocks
        - A baseline_path for the connector
        - A gen_lane_connectors_scaled_width_polygons entry
        """
        # Build a set of existing connector pairs to avoid duplicates
        existing_pairs = self._load_existing_connector_pairs()

        # Determine next available FIDs (avoid conflicts with intersection-created entries)
        self.cursor.execute("SELECT COALESCE(MAX(fid), 0) FROM lane_connectors")
        next_connector_fid = self.cursor.fetchone()[0] + 1

        self.cursor.execute("SELECT COALESCE(MAX(fid), 0) FROM lane_group_connectors")
        next_lgc_fid = self.cursor.fetchone()[0] + 1

        # Every lane_group_connectors / lane_connectors row MUST have a non-NULL
        # integer intersection_fid.  When the column contains any NULL, pandas
        # promotes the whole column to float64 → str(1) becomes '1.0' → KeyError
        # in NuPlan's map lookup (NuPlanIntersection, NuPlanRoadBlockConnector).
        #
        # Reuse an existing intersection fid created by IntersectionPopulator.
        # We must NOT create a dummy at (0,0) because map coordinates can include
        # the origin — NuPlan spatial queries (is_in_layer, _initialize_drivable_area)
        # would find a spurious intersection.
        self.cursor.execute("SELECT fid FROM intersections LIMIT 1")
        row = self.cursor.fetchone()
        if row:
            dummy_intersection_fid = row[0]
        else:
            # No intersections exist yet (unlikely). Create one far outside the map.
            self.cursor.execute(
                "SELECT MIN(minx)-1e6, MIN(miny)-1e6 "
                "FROM rtree_lanes_polygons_geom")
            offset = self.cursor.fetchone()
            far_x = offset[0] if offset and offset[0] is not None else -1e9
            far_y = offset[1] if offset and offset[1] is not None else -1e9
            self.cursor.execute("SELECT COALESCE(MAX(fid), 0) FROM intersections")
            dummy_intersection_fid = self.cursor.fetchone()[0] + 1
            dummy_geom = self._make_dummy_point_gpkg(far_x, far_y)
            self.cursor.execute(
                "INSERT INTO intersections (fid, geom, creator_id, name) "
                "VALUES (?, ?, 'core2nuplan_connectivity', 'connectivity_dummy')",
                (dummy_intersection_fid, dummy_geom))

        created_count = 0
        # Cache for lane_group_connector per (from_rb, to_rb) pair
        lgc_cache: Dict[tuple, int] = {}

        for lane_idx, lane_info in enumerate(self.episode_map.lane_infos):
            if lane_idx not in self.lane_idx_to_fid:
                continue

            current_fid = self.lane_idx_to_fid[lane_idx]

            # Skip lanes that were converted to intersection connectors
            if current_fid in self.converted_lane_fids:
                continue

            if not hasattr(lane_info, "successors") or not lane_info.successors:
                continue

            for succ_idx in lane_info.successors:
                if succ_idx not in self.lane_idx_to_fid:
                    continue

                succ_fid = self.lane_idx_to_fid[succ_idx]

                # Skip successors that were converted to intersection connectors
                if succ_fid in self.converted_lane_fids:
                    continue

                # Skip if connector already exists (from intersection populator)
                pair = (current_fid, succ_fid)
                if pair in existing_pairs:
                    continue

                # ── Direction filter ──────────────────────────────────
                # DeepScenario 'successors' can include backward/adjacent
                # links.  Only create the connector if the END of the
                # current lane is near the START of the successor
                # (= forward connection).  Backward connections create
                # 2-node cycles that cause OOM in planners' BFS (which
                # has no visited-set, only a depth limit of 30).
                try:
                    cur_info = self.episode_map.lane_infos[lane_idx]
                    suc_info = self.episode_map.lane_infos[succ_idx]
                    cur_cl = self.episode_map.lane_centerlines[
                        cur_info.centerline_indices[0]:cur_info.centerline_indices[1]
                    ]
                    suc_cl = self.episode_map.lane_centerlines[
                        suc_info.centerline_indices[0]:suc_info.centerline_indices[1]
                    ]
                    if len(cur_cl) > 0 and len(suc_cl) > 0:
                        fwd_dist = float(np.linalg.norm(cur_cl[-1][:2] - suc_cl[0][:2]))
                        bwd_dist = float(np.linalg.norm(cur_cl[-1][:2] - suc_cl[-1][:2]))
                        if bwd_dist < fwd_dist and fwd_dist > 5.0:
                            # End of exit lane is closer to END of entry
                            # lane → backward connection, skip it.
                            continue
                except (IndexError, TypeError):
                    pass  # Geometry unavailable — allow the connector

                # Get roadblock FIDs
                exit_rb_fid = self.lane_id_to_roadblock_fid.get(current_fid, current_fid)
                entry_rb_fid = self.lane_id_to_roadblock_fid.get(succ_fid, succ_fid)

                # Get or create lane_group_connector for this roadblock pair
                rb_pair = (exit_rb_fid, entry_rb_fid)
                if rb_pair not in lgc_cache:
                    lgc_fid = next_lgc_fid
                    next_lgc_fid += 1
                    lgc_cache[rb_pair] = lgc_fid
                    # Defer insertion until we have geometry
                    lgc_cache[rb_pair] = {"fid": lgc_fid, "inserted": False}
                lgc_entry = lgc_cache[rb_pair]
                lgc_fid = lgc_entry["fid"]

                # Build connector geometry
                line_wkb, polygon_wkb, speed_limit = self._build_connector_geometry(
                    lane_idx, succ_idx
                )
                if line_wkb is None:
                    continue

                connector_fid = next_connector_fid
                next_connector_fid += 1

                # Look up exit lane's boundary fids to use for the connector
                # NULL boundaries cause pandas to promote int columns to float64,
                # which makes NuPlan look up '205.0' instead of '205' → KeyError
                self.cursor.execute(
                    "SELECT left_boundary_fid, right_boundary_fid FROM lanes_polygons WHERE fid = ?",
                    (current_fid,),
                )
                bnd_row = self.cursor.fetchone()
                left_bnd_fid = bnd_row[0] if bnd_row else None
                right_bnd_fid = bnd_row[1] if bnd_row else None

                # Insert lane_group_connector if not yet inserted
                if not lgc_entry["inserted"]:
                    self.cursor.execute(
                        """
                        INSERT INTO lane_group_connectors (
                            fid, geom, intersection_fid, from_lane_group_fid, to_lane_group_fid,
                            creator_id, from_edge_fid, to_edge_fid,
                            left_boundary_fid, right_boundary_fid
                        )
                        VALUES (?, ?, ?, ?, ?, 'core2nuplan_connectivity', ?, ?, ?, ?)
                    """,
                        (
                            lgc_fid,
                            polygon_wkb,
                            dummy_intersection_fid,
                            exit_rb_fid,
                            entry_rb_fid,
                            current_fid,
                            succ_fid,
                            left_bnd_fid,
                            right_bnd_fid,
                        ),
                    )
                    lgc_entry["inserted"] = True

                # Insert lane_connector
                # exit_lane_fid = source (current lane), entry_lane_fid = destination (successor)
                self.cursor.execute(
                    """
                    INSERT INTO lane_connectors (
                        fid, geom, intersection_fid,
                        exit_lane_fid, entry_lane_fid,
                        exit_lane_group_fid, entry_lane_group_fid,
                        lane_group_connector_fid, speed_limit_mps, creator_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'core2nuplan_connectivity')
                """,
                    (
                        connector_fid,
                        line_wkb,
                        dummy_intersection_fid,
                        current_fid,
                        succ_fid,
                        exit_rb_fid,
                        entry_rb_fid,
                        lgc_fid,
                        speed_limit,
                    ),
                )

                # Insert baseline_path for connector
                self.cursor.execute(
                    """
                    INSERT INTO baseline_paths (
                        geom, path_type_fid, creator_id,
                        lane_fid, lane_connector_fid, dubins_node_fids
                    )
                    VALUES (?, 0, 'core2nuplan', NULL, ?, '')
                """,
                    (line_wkb, connector_fid),
                )
                baseline_fid = self.cursor.lastrowid

                # Insert gen_lane_connectors_scaled_width_polygons
                self.cursor.execute(
                    """
                    INSERT INTO gen_lane_connectors_scaled_width_polygons (
                        geom, baseline_path_fid, lane_connector_fid,
                        left_boundary_fid, right_boundary_fid, creator_id
                    )
                    VALUES (?, ?, ?, ?, ?, 'core2nuplan_connectivity')
                """,
                    (polygon_wkb, baseline_fid, connector_fid, left_bnd_fid, right_bnd_fid),
                )

                existing_pairs.add(pair)
                created_count += 1

        logger.debug(
            f"  Created {created_count} lane_connectors and "
            f"{sum(1 for v in lgc_cache.values() if isinstance(v, dict) and v.get('inserted'))} "
            f"lane_group_connectors for non-intersection lane succession"
        )

    @staticmethod
    def _make_dummy_point_gpkg(x: float = 0.0, y: float = 0.0) -> bytes:
        """Create a minimal GeoPackage point geometry.

        Used for the dummy intersection row (fallback when no real intersections
        exist). Placed far from the map so spatial queries won't find it.
        """
        import struct
        # GeoPackage Binary Header (8 bytes):
        #   magic 'GP', version 0, flags 0x01 (little-endian, no envelope), srs_id 0
        header = b'GP' + struct.pack('<BBi', 0, 1, 0)
        # Standard WKB Point (little-endian): type=1, x, y
        wkb_point = struct.pack('<Bidd', 1, 1, x, y)
        return header + wkb_point

    def _load_existing_connector_pairs(self) -> Set[tuple]:
        """Load existing (exit_lane_fid, entry_lane_fid) pairs from lane_connectors.

        Returns:
            Set of (exit_fid, entry_fid) tuples already in the database.
        """
        self.cursor.execute("SELECT exit_lane_fid, entry_lane_fid FROM lane_connectors")
        pairs = set()
        for row in self.cursor.fetchall():
            exit_fid, entry_fid = row
            if exit_fid is not None and entry_fid is not None:
                try:
                    pairs.add((int(exit_fid), int(entry_fid)))
                except (ValueError, TypeError):
                    pass
        return pairs

    def _build_connector_geometry(self, exit_lane_idx: int, entry_lane_idx: int):
        """Build WKB geometry for a lane connector.

        Creates a linestring from the end of the exit lane's centerline to the
        start of the entry lane's centerline, and a polygon connecting the
        boundary endpoints.

        Args:
            exit_lane_idx: Index of the source lane in episode_map.lane_infos
            entry_lane_idx: Index of the destination lane in episode_map.lane_infos

        Returns:
            Tuple of (line_wkb, polygon_wkb, speed_limit) or (None, None, None) on failure.
        """
        try:
            exit_info = self.episode_map.lane_infos[exit_lane_idx]
            entry_info = self.episode_map.lane_infos[entry_lane_idx]

            # Get centerline endpoints
            exit_cl = self.episode_map.lane_centerlines[
                exit_info.centerline_indices[0] : exit_info.centerline_indices[1]
            ]
            entry_cl = self.episode_map.lane_centerlines[
                entry_info.centerline_indices[0] : entry_info.centerline_indices[1]
            ]

            if len(exit_cl) == 0 or len(entry_cl) == 0:
                return None, None, None

            # Create connecting linestring: end of exit → start of entry
            end_pt = exit_cl[-1]
            start_pt = entry_cl[0]

            # If points are nearly identical, offset slightly to create valid linestring
            if np.linalg.norm(end_pt[:2] - start_pt[:2]) < 0.01:
                mid_pt = (end_pt + start_pt) / 2.0
                offset = np.zeros_like(end_pt)
                offset[0] = 0.05  # 5cm offset
                connector_pts = np.vstack([end_pt - offset, mid_pt, start_pt + offset])
            else:
                connector_pts = np.vstack([end_pt, start_pt])

            line_wkb = self.geo.encode_linestring(connector_pts)

            # Create polygon from boundary endpoints
            exit_left = self.episode_map.lane_left_boundaries[
                exit_info.left_boundary_indices[1] - 1
            ]
            exit_right = self.episode_map.lane_right_boundaries[
                exit_info.right_boundary_indices[1] - 1
            ]
            entry_left = self.episode_map.lane_left_boundaries[
                entry_info.left_boundary_indices[0]
            ]
            entry_right = self.episode_map.lane_right_boundaries[
                entry_info.right_boundary_indices[0]
            ]

            # Quadrilateral: exit_left → entry_left → entry_right → exit_right
            polygon_pts = np.vstack([exit_left, entry_left, entry_right, exit_right])

            # Check if polygon is degenerate (all points nearly the same)
            if np.ptp(polygon_pts[:, :2], axis=0).max() < 0.1:
                # Create a small square around the midpoint
                mid = polygon_pts[:, :2].mean(axis=0)
                sq = np.array(
                    [
                        [mid[0] - 0.5, mid[1] - 0.5],
                        [mid[0] + 0.5, mid[1] - 0.5],
                        [mid[0] + 0.5, mid[1] + 0.5],
                        [mid[0] - 0.5, mid[1] + 0.5],
                    ]
                )
                # Pad to match expected shape
                polygon_pts = np.column_stack(
                    [sq, np.zeros((4, polygon_pts.shape[1] - 2))]
                )

            polygon_wkb = self.geo.encode_polygon(polygon_pts)

            # Speed limit from exit lane
            speed_limit = exit_info.speed_limit
            if speed_limit is None or (isinstance(speed_limit, (int, float)) and speed_limit < 0):
                speed_limit = 13.9
            speed_limit = float(speed_limit)

            return line_wkb, polygon_wkb, speed_limit

        except (IndexError, ValueError, TypeError) as e:
            logger.debug(f"  Could not build connector geometry for lanes {exit_lane_idx}→{entry_lane_idx}: {e}")
            return None, None, None
