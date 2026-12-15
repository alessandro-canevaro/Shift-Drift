# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Map Converter - converts EpisodeMap to NuPlan GeoPackage format.

This module provides a modular architecture for map conversion using specialized
builders and populators for each aspect of the map.
"""

import os
import sqlite3
import logging
from typing import Tuple

import numpy as np

from bevad_sim.data_interface.episode_map import EpisodeMap

from .schema import MapSchema
from .geometry_utils import MapGeometryEncoder, SpatialBoundsCalculator, SpatialIndexBuilder
from .populators import LanePopulator, IntersectionPopulator, MetadataPopulator, RoadSegmentPopulator, ConnectivityPopulator
from .populators.lane_populator import CrosswalkPopulator

logger = logging.getLogger(__name__)


class MapConverter:
    """Converts EpisodeMap to NuPlan GeoPackage format.
    
    This class orchestrates the conversion process using specialized components:
    - MapSchema: Creates database schema and GeoPackage metadata
    - MapGeometryEncoder: Handles WKB encoding with UTM coordinates
    - LanePopulator: Populates lanes, boundaries, and lane groups
    - IntersectionPopulator: Detects and creates intersection polygons
    - SpatialBoundsCalculator: Updates bounding boxes for spatial queries
    - SpatialIndexBuilder: Creates R-tree indexes for performance
    """
    
    def __init__(self, episode_map: EpisodeMap, output_path: str, map_name: str,
                 origin_offset: Tuple[float, float], gps_origin: Tuple[float, float],
                 map_root: str = None):
        """Initialize map converter.
        
        Args:
            episode_map: EpisodeMap from CoreContainer  
            output_path: Path where .gpkg file will be created
            map_name: Name for the map (location identifier)
            origin_offset: (x, y) offset to align with ego poses
            gps_origin: (latitude, longitude) GPS origin
            map_root: Root directory for maps (if None, computed from output_path)
        """
        self.episode_map = episode_map
        self.output_path = output_path
        self.map_name = map_name
        self.origin_offset = origin_offset
        self.gps_origin = gps_origin
        self.map_root = map_root
        
        # Database connection (created during conversion)
        self.conn = None
        
        # Mappings exposed for external use
        self.lane_id_to_roadblock_fid = {}
    
    def convert(self, map_version: str = "1.0.0") -> str:
        """Convert the map to NuPlan format.
        
        Args:
            map_version: Version string for the map metadata
            
        Returns:
            Path to the created metadata JSON file
        """
        logger.debug(f"Converting map to NuPlan format: {self.output_path}")
        
        # Remove existing file if it exists
        if os.path.exists(self.output_path):
            os.remove(self.output_path)
        
        # Create database and schema
        self.conn = sqlite3.connect(self.output_path)
        schema = MapSchema(self.conn)
        schema.create_all_tables()
        schema.populate_meta(self.map_name, map_version)
        
        # Create geometry encoder
        geo_encoder = MapGeometryEncoder(self.gps_origin, self.origin_offset)
        
        # Populate tables using specialized populators
        self._populate_lanes(geo_encoder)
        self._populate_crosswalks(geo_encoder)
        self._populate_intersections()
        self._populate_connectivity(geo_encoder)  # Must come after lanes and intersections
        self._break_roadblock_cycles()  # Must come after all connectors are created
        self._populate_road_segments()  # Must come after lanes and intersections
        # Traffic lights removed - DeepScenario has no traffic light data
        self._populate_metadata()
        
        # Update spatial data (critical for NuPlan queries)
        self._update_spatial_data()
        
        # Commit and close
        self.conn.commit()
        self.conn.close()
        
        logger.debug(f"✓ Map conversion complete!")
        
        # NOTE: Map metadata JSON is created by update_map_metadata() in main.py
        # after all maps are converted to avoid race conditions in multiprocessing
        
        return self.output_path
    
    # NOTE: This method has been removed to prevent race conditions.
    # The map metadata JSON file (1.0.0.json) is now created ONLY by
    # update_map_metadata() in main.py after all maps are converted.
    # This ensures thread-safe operation during multiprocessing batch conversions.
    
    def _populate_lanes(self, geo_encoder: MapGeometryEncoder):
        """Populate lanes, boundaries, and lane groups."""
        lane_pop = LanePopulator(self.conn, self.episode_map, geo_encoder)
        lane_pop.populate()
        
        # Expose mappings for traffic light populator
        self.lane_id_to_roadblock_fid = lane_pop.lane_id_to_roadblock_fid
        self.lane_idx_to_fid = lane_pop.lane_idx_to_fid
    
    def _populate_crosswalks(self, geo_encoder: MapGeometryEncoder):
        """Populate crosswalks."""
        crosswalk_pop = CrosswalkPopulator(self.conn, self.episode_map, geo_encoder)
        crosswalk_pop.populate()
    
    def _populate_intersections(self):
        """Detect and create intersection polygons and convert overlapping lanes to lane_connectors."""
        intersection_pop = IntersectionPopulator(
            self.conn,
            self.episode_map,
            self.lane_idx_to_fid,
            self.lane_id_to_roadblock_fid
        )
        intersection_pop.populate()
        # Store which lanes were converted to connectors
        self.converted_lane_fids = intersection_pop.converted_lane_fids
    
    def _populate_connectivity(self, geo_encoder: MapGeometryEncoder):
        """Create lane_connectors for all non-intersection lane succession.
        
        This is critical for NuPlan's lane graph traversal. Without these connectors,
        lane.outgoing_edges returns empty and planners cannot build reference lines.
        """
        connectivity_pop = ConnectivityPopulator(
            self.conn,
            self.episode_map,
            self.lane_idx_to_fid,
            self.lane_id_to_roadblock_fid,
            self.converted_lane_fids,
            geo_encoder
        )
        connectivity_pop.populate()
    
    def _break_roadblock_cycles(self):
        """Break ALL cycles in the roadblock graph using Tarjan's SCC.

        Diffusion/carl planners use a BFS with NO visited-set (only a depth
        limit of 30).  Any cycle (2-node, 3-node, …) causes the queue to
        grow exponentially → OOM.

        Algorithm:
        1. Find all strongly-connected components (SCCs) with >1 node.
        2. For each SCC, iteratively remove edges until it is acyclic:
           a. Prefer connectivity-created lgcs (pure connectors, safe to delete).
           b. Score edges by forward distance — largest = most "backward".
           c. After exhausting connectivity edges, redirect intersection lgcs
              to be self-loops (from=to=self) so they become dead-ends in the
              routing graph while preserving their roadblock geometry.
        """
        cursor = self.conn.cursor()

        # ── helpers ──────────────────────────────────────────────────
        cl_cache = {}

        def _get_centerline(lane_fid):
            if lane_fid in cl_cache:
                return cl_cache[lane_fid]
            for idx, fid in self.lane_idx_to_fid.items():
                if fid == lane_fid:
                    info = self.episode_map.lane_infos[idx]
                    cl = self.episode_map.lane_centerlines[
                        info.centerline_indices[0]:info.centerline_indices[1]
                    ]
                    cl_cache[lane_fid] = cl
                    return cl
            cl_cache[lane_fid] = None
            return None

        def _avg_fwd_dist(lgc_fid):
            """Average exit-end→entry-start distance (large = backward)."""
            cursor.execute(
                "SELECT exit_lane_fid, entry_lane_fid FROM lane_connectors "
                "WHERE lane_group_connector_fid = ?", (lgc_fid,))
            dists = []
            for exit_fid, entry_fid in cursor.fetchall():
                ecl = _get_centerline(exit_fid)
                ncl = _get_centerline(entry_fid)
                if ecl is not None and ncl is not None \
                        and len(ecl) > 0 and len(ncl) > 0:
                    dists.append(float(np.linalg.norm(ecl[-1][:2] - ncl[0][:2])))
            return sum(dists) / len(dists) if dists else 0.0

        def _load_graph():
            """Load adjacency from lane_group_connectors."""
            cursor.execute(
                "SELECT fid, from_lane_group_fid, to_lane_group_fid, creator_id "
                "FROM lane_group_connectors")
            adj = {}       # node → [node]
            edges = {}     # (from, to) → [(lgc_fid, creator_id)]
            for fid, frm, to, cid in cursor.fetchall():
                adj.setdefault(frm, []).append(to)
                edges.setdefault((frm, to), []).append((fid, cid))
            return adj, edges

        def _tarjan_sccs(adj):
            """Find all SCCs with >1 node using iterative Tarjan."""
            idx_counter = [0]
            stack = []
            lowlink = {}
            index = {}
            on_stack = set()
            result = []
            nodes = set(adj.keys())
            for targets in adj.values():
                nodes.update(targets)

            # Iterative Tarjan to avoid recursion-limit issues
            for start in nodes:
                if start in index:
                    continue
                work = [(start, 0)]  # (node, neighbor_index)
                call_stack = []
                while work:
                    v, ni = work[-1]
                    if ni == 0:
                        index[v] = lowlink[v] = idx_counter[0]
                        idx_counter[0] += 1
                        stack.append(v)
                        on_stack.add(v)
                    neighbors = adj.get(v, [])
                    if ni < len(neighbors):
                        work[-1] = (v, ni + 1)
                        w = neighbors[ni]
                        if w not in index:
                            work.append((w, 0))
                        elif w in on_stack:
                            lowlink[v] = min(lowlink[v], index[w])
                    else:
                        work.pop()
                        if work:
                            parent = work[-1][0]
                            lowlink[parent] = min(lowlink[parent], lowlink[v])
                        if lowlink[v] == index[v]:
                            scc = []
                            while True:
                                w = stack.pop()
                                on_stack.discard(w)
                                scc.append(w)
                                if w == v:
                                    break
                            if len(scc) > 1:
                                result.append(set(scc))
            return result

        def _delete_lgc(lgc_fid):
            """Fully delete a connectivity-created lgc + children."""
            cursor.execute(
                "DELETE FROM gen_lane_connectors_scaled_width_polygons "
                "WHERE lane_connector_fid IN ("
                "  SELECT fid FROM lane_connectors"
                "  WHERE lane_group_connector_fid = ?)", (lgc_fid,))
            cursor.execute(
                "DELETE FROM baseline_paths "
                "WHERE lane_connector_fid IN ("
                "  SELECT fid FROM lane_connectors"
                "  WHERE lane_group_connector_fid = ?)", (lgc_fid,))
            cursor.execute(
                "DELETE FROM lane_connectors WHERE lane_group_connector_fid = ?",
                (lgc_fid,))
            cursor.execute(
                "DELETE FROM lane_group_connectors WHERE fid = ?", (lgc_fid,))

        def _make_self_loop(lgc_fid):
            """Neutralise an intersection lgc by making it a self-loop.

            Sets from_lane_group_fid = to_lane_group_fid so the lgc points
            from the destination roadblock back to itself.  This breaks the
            cycle while keeping both fids as valid lane_groups_polygons entries
            (important: NuPlan resolves these fids as NuPlanRoadBlock objects).
            """
            cursor.execute(
                "UPDATE lane_group_connectors "
                "SET from_lane_group_fid = to_lane_group_fid "
                "WHERE fid = ?", (lgc_fid,))

        # ── main loop: find SCCs, remove edges, repeat ───────────────
        total_deleted = 0
        total_selflooped = 0

        for iteration in range(50):  # safety limit
            adj, edges = _load_graph()
            sccs = _tarjan_sccs(adj)
            if not sccs:
                break

            # Collect candidate edges to remove from all SCCs
            removed_any = False
            for scc in sccs:
                # Gather edges within this SCC
                scc_edges = []
                for n in scc:
                    for nb in adj.get(n, []):
                        if nb in scc:
                            for lgc_fid, cid in edges.get((n, nb), []):
                                scc_edges.append((lgc_fid, n, nb, cid))

                # Sort: connectivity-created first, then by fwd_dist descending
                # (largest fwd_dist = most backward = best to remove)
                scc_edges.sort(key=lambda e: (
                    0 if e[3] != 'core2nuplan_intersection' else 1,
                    -_avg_fwd_dist(e[0])
                ))

                # Remove the top candidate
                if scc_edges:
                    lgc_fid, frm, to, cid = scc_edges[0]
                    if cid != 'core2nuplan_intersection':
                        _delete_lgc(lgc_fid)
                        total_deleted += 1
                    else:
                        _make_self_loop(lgc_fid)
                        total_selflooped += 1
                    removed_any = True

            if not removed_any:
                break

        n = total_deleted + total_selflooped
        if n:
            logger.debug(
                f"Broke roadblock cycles: {total_deleted} edges deleted, "
                f"{total_selflooped} intersection-lgcs self-looped "
                f"({iteration + 1} iterations)"
            )
    
    def _populate_road_segments(self):
        """Create road segments from lane groups (excluding intersections)."""
        road_segment_pop = RoadSegmentPopulator(self.conn)
        road_segment_pop.populate()
    
    def _populate_metadata(self):
        """Populate empty tables with dummy data."""
        metadata_pop = MetadataPopulator(self.conn, self.map_name, self.output_path)
        metadata_pop.populate_empty_tables()
    
    def _update_spatial_data(self):
        """Update spatial bounds and create R-tree indexes."""
        # Update bounding boxes
        bounds_calc = SpatialBoundsCalculator(self.conn)
        bounds_calc.update_all_bounds()
        
        # Create spatial indexes
        index_builder = SpatialIndexBuilder(self.conn)
        index_builder.create_all_indexes()

