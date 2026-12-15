# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Lane and lane group population for NuPlan map."""

import sqlite3
import numpy as np
from typing import Set, Dict
from bevad_sim.data_interface.episode_map import EpisodeMap
from ..geometry_utils import MapGeometryEncoder


class LanePopulator:
    """Populates lane, boundary, and lane_group tables."""
    
    def __init__(self, conn: sqlite3.Connection, episode_map: EpisodeMap, 
                 geometry_encoder: MapGeometryEncoder):
        """Initialize lane populator.
        
        Args:
            conn: SQLite database connection
            episode_map: Source map data
            geometry_encoder: Geometry encoding utility
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.episode_map = episode_map
        self.geo = geometry_encoder
        
        # Mappings created during population
        self.lane_id_to_roadblock_fid = {}
        self.lane_idx_to_fid = {}
        self.traffic_light_lane_indices = set()
    
    def populate(self):
        """Populate all lane-related tables."""
        self._identify_traffic_light_lanes()
        self._populate_lanes_and_boundaries()
        self._populate_lane_groups()
    
    def _identify_traffic_light_lanes(self):
        """Identify lanes that have traffic lights."""
        # DeepScenario has no traffic light data - skip
        return
    
    def _populate_lanes_and_boundaries(self):
        """Populate lanes_polygons, baseline_paths, and boundaries tables."""
        
        for lane_idx, lane_info in enumerate(self.episode_map.lane_infos):
            # CRITICAL: Skip lanes that will be created as lane_connectors (traffic light lanes)
            # Traffic light lanes removed - DeepScenario has no traffic lights
            if lane_idx in self.traffic_light_lane_indices:
                continue
            
            # Use original lane ID as FID to preserve lane IDs through conversion
            # This ensures route extraction returns the correct lane IDs
            if hasattr(lane_info, 'lane_id') and lane_info.lane_id is not None:
                try:
                    lane_fid = int(lane_info.lane_id)
                except (ValueError, TypeError):
                    # Fallback to index if lane_id is invalid
                    lane_fid = lane_idx + 1
            else:
                # Fallback to index if no lane_id
                lane_fid = lane_idx + 1
            
            roadblock_fid = lane_fid
            
            # Store mappings
            self.lane_idx_to_fid[lane_idx] = lane_fid
            self.lane_id_to_roadblock_fid[lane_fid] = roadblock_fid
            
            # Extract geometry
            centerline = self._extract_centerline(lane_info)
            left_boundary = self._extract_left_boundary(lane_info)
            right_boundary = self._extract_right_boundary(lane_info)
            
            # Ensure left and right boundaries traverse in the same direction
            # Check if boundaries are aligned by comparing start/end proximity
            left_start, left_end = left_boundary[0, :2], left_boundary[-1, :2]
            right_start, right_end = right_boundary[0, :2], right_boundary[-1, :2]
            
            dist_start_start = np.linalg.norm(left_start - right_start)
            dist_start_end = np.linalg.norm(left_start - right_end)
            
            # If left start is closer to right end than right start, boundaries traverse in opposite directions
            # In this case, flip the right boundary so they traverse in the same direction
            if dist_start_end < dist_start_start:
                right_boundary = right_boundary[::-1]
            
            # Create lane polygon: left boundary forward + right boundary reversed
            polygon_points = np.vstack([left_boundary, right_boundary[::-1]])
            
            # Encode geometries
            centerline_wkb = self.geo.encode_linestring(centerline)
            polygon_wkb = self.geo.encode_polygon(polygon_points)
            left_wkb = self.geo.encode_linestring(left_boundary)
            right_wkb = self.geo.encode_linestring(right_boundary)
            
            # Insert boundaries
            self.cursor.execute("""
                INSERT INTO boundaries (geom, boundary_type_fid, creator_id)
                VALUES (?, ?, 'core2nuplan')
            """, (left_wkb, lane_info.left_boundary_type))
            left_boundary_fid = self.cursor.lastrowid
            
            self.cursor.execute("""
                INSERT INTO boundaries (geom, boundary_type_fid, creator_id)
                VALUES (?, ?, 'core2nuplan')
            """, (right_wkb, lane_info.right_boundary_type))
            right_boundary_fid = self.cursor.lastrowid
            
            # Insert baseline path (centerline)
            self.cursor.execute("""
                INSERT INTO baseline_paths (geom, path_type_fid, creator_id, lane_fid, lane_connector_fid, dubins_node_fids)
                VALUES (?, 0, 'core2nuplan', ?, NULL, '')
            """, (centerline_wkb, lane_fid))
            
            # Get speed limit
            speed_limit = self._get_speed_limit(lane_info)
            
            # Insert lane polygon with explicit FID to preserve original lane IDs
            self.cursor.execute("""
                INSERT INTO lanes_polygons (fid, geom, lane_group_fid, lane_fid, lane_index, creator_id, 
                                          lane_type_fid, speed_limit_mps, left_boundary_fid, right_boundary_fid)
                VALUES (?, ?, ?, ?, 0, 'core2nuplan', ?, ?, ?, ?)
            """, (lane_fid, polygon_wkb, roadblock_fid, lane_fid, lane_info.lane_type, speed_limit, 
                  left_boundary_fid, right_boundary_fid))
    
    def _populate_lane_groups(self):
        """Populate lane_groups_polygons table (roadblocks).
        
        Creates one lane group per lane using the lane's geometry.
        """
        # Get all lanes with their geometries and boundaries
        self.cursor.execute("""
            SELECT lane_fid, geom, left_boundary_fid, right_boundary_fid
            FROM lanes_polygons
        """)
        
        for lane_fid, geom, left_boundary_fid, right_boundary_fid in self.cursor.fetchall():
            # Use the same geometry as the lane for the roadblock
            # Include boundary references for proper map structure
            self.cursor.execute("""
                INSERT INTO lane_groups_polygons (fid, geom, creator_id, left_boundary_fid, right_boundary_fid, from_edge_fid, to_edge_fid)
                VALUES (?, ?, 'core2nuplan', ?, ?, NULL, NULL)
            """, (lane_fid, geom, left_boundary_fid, right_boundary_fid))
    
    def _extract_centerline(self, lane_info) -> np.ndarray:
        """Extract centerline points from lane info."""
        start_idx, end_idx = lane_info.centerline_indices
        return self.episode_map.lane_centerlines[start_idx:end_idx]
    
    def _extract_left_boundary(self, lane_info) -> np.ndarray:
        """Extract left boundary points from lane info."""
        start_idx, end_idx = lane_info.left_boundary_indices
        return self.episode_map.lane_left_boundaries[start_idx:end_idx]
    
    def _extract_right_boundary(self, lane_info) -> np.ndarray:
        """Extract right boundary points from lane info."""
        start_idx, end_idx = lane_info.right_boundary_indices
        return self.episode_map.lane_right_boundaries[start_idx:end_idx]
    
    def _get_speed_limit(self, lane_info) -> float:
        """Get speed limit with proper type conversion."""
        speed_limit = lane_info.speed_limit
        if speed_limit is None:
            return 13.9  # Default ~50 km/h
        elif isinstance(speed_limit, str):
            try:
                return float(speed_limit)
            except (ValueError, TypeError):
                return 13.9
        return float(speed_limit)


class CrosswalkPopulator:
    """Populates crosswalk table."""
    
    def __init__(self, conn: sqlite3.Connection, episode_map: EpisodeMap, 
                 geometry_encoder: MapGeometryEncoder):
        """Initialize crosswalk populator.
        
        Args:
            conn: SQLite database connection
            episode_map: Source map data
            geometry_encoder: Geometry encoding utility
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.episode_map = episode_map
        self.geo = geometry_encoder
    
    def populate(self):
        """Populate crosswalks table."""
        for cw_info in self.episode_map.crosswalk_infos:
            start_idx, end_idx = cw_info.poly_indices
            cw_polygon = self.episode_map.crosswalks[start_idx:end_idx]
            
            cw_wkb = self.geo.encode_polygon(cw_polygon)
            
            self.cursor.execute("""
                INSERT INTO crosswalks (geom, creator_id)
                VALUES (?, 'core2nuplan')
            """, (cw_wkb,))
