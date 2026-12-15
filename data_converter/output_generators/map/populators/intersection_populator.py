# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Intersection detection and population for NuPlan map."""

import sqlite3
import struct
import numpy as np
from shapely import wkb as shapely_wkb
from shapely.ops import unary_union


class IntersectionPopulator:
    """Detects and creates intersection polygons where lanes overlap."""
    
    def __init__(self, conn: sqlite3.Connection, episode_map=None, lane_idx_to_fid=None, lane_id_to_roadblock_fid=None):
        """Initialize intersection populator.
        
        Args:
            conn: SQLite database connection
            episode_map: EpisodeMap with lane connectivity info (optional)
            lane_idx_to_fid: Mapping from lane index to fid (optional)
            lane_id_to_roadblock_fid: Mapping from lane_id to roadblock fid (optional)
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.episode_map = episode_map
        self.lane_idx_to_fid = lane_idx_to_fid or {}
        self.lane_id_to_roadblock_fid = lane_id_to_roadblock_fid or {}
        # Track which lanes have been converted to lane_connectors
        self.converted_lane_fids = set()
        # Cached fallback lane list (populated lazily)
        self._fallback_lanes_cache = None

    def _get_fallback_lanes(self):
        """Return list of (fid, lane_group_fid) from lanes_polygons for fallback.
        
        Cached after first call.  Used when BFS can't find valid pred/succ.
        """
        if self._fallback_lanes_cache is None:
            self.cursor.execute(
                "SELECT fid, lane_group_fid FROM lanes_polygons ORDER BY fid")
            self._fallback_lanes_cache = self.cursor.fetchall()
        return self._fallback_lanes_cache

    def _pick_fallback(self, seed, offset=0):
        """Pick a fallback lane from lanes_polygons, distributed by seed.
        
        Returns (lane_fid, lane_group_fid) or (None, None) if no lanes exist.
        Different offset values give different lanes for the same seed.
        """
        lanes = self._get_fallback_lanes()
        if not lanes:
            return None, None
        idx = (seed + offset * 7 + 3) % len(lanes)
        return lanes[idx]
    
    def populate(self):
        """Detect lane overlaps and create intersection polygons.
        
        Critical for NuPlan's route extraction logic which checks:
        - if is_in_layer(pose, LANE): query LANE layer
        - elif is_in_layer(pose, INTERSECTION): query LANE_CONNECTOR layer
        """
        #print("  Detecting lane overlaps for intersection creation...")
        
        # Load all lane polygons
        lanes = self._load_lane_geometries()
        
        # Find overlapping lane groups
        overlapping_groups = self._find_overlapping_groups(lanes)
        
        #print(f"  Found {len(overlapping_groups)} junction areas with overlapping lanes")
        
        # Create intersection polygons
        intersection_count = self._create_intersection_polygons(lanes, overlapping_groups)
        
        #print(f"✓ Created {intersection_count} intersection polygons")
    
    def _load_lane_geometries(self):
        """Load all lane polygon geometries from database.
        
        Returns:
            List of (fid, shapely_geometry) tuples
        """
        self.cursor.execute("SELECT fid, geom FROM lanes_polygons")
        lanes = []
        
        for fid, geom_bytes in self.cursor.fetchall():
            # Skip GeoPackage header to get standard WKB
            geom_data = bytes(geom_bytes)
            
            # Parse header to find WKB offset
            flags = geom_data[3]
            envelope_type = (flags >> 1) & 0x07
            envelope_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
            envelope_size = envelope_sizes.get(envelope_type, 0)
            wkb_offset = 8 + envelope_size
            
            # Load standard WKB using shapely
            geom = shapely_wkb.loads(geom_data[wkb_offset:])
            lanes.append((fid, geom))
        
        return lanes
    
    def _find_overlapping_groups(self, lanes):
        """Find groups of lanes that significantly overlap.
        
        Args:
            lanes: List of (fid, geometry) tuples
            
        Returns:
            List of sets, where each set contains fids of overlapping lanes
        """
        overlapping_groups = []
        processed_lanes = set()
        
        for i, (fid1, geom1) in enumerate(lanes):
            if fid1 in processed_lanes:
                continue
            
            # Find all lanes that overlap with this one
            overlapping = {fid1}
            for j, (fid2, geom2) in enumerate(lanes):
                if i != j and fid2 not in processed_lanes:
                    try:
                        if geom1.intersects(geom2):
                            intersection = geom1.intersection(geom2)
                            # Only count significant overlaps (> 1 sq meter)
                            if intersection.area > 1.0:
                                overlapping.add(fid2)
                    except Exception:
                        # Skip invalid geometries
                        continue
            
            # If multiple lanes overlap, create an intersection group
            if len(overlapping) >= 2:
                overlapping_groups.append(overlapping)
                processed_lanes.update(overlapping)
        
        return overlapping_groups
    
    def _create_intersection_polygons(self, lanes, overlapping_groups):
        """Create intersection polygons for overlapping lane groups.
        
        Args:
            lanes: List of (fid, geometry) tuples
            overlapping_groups: List of sets of overlapping lane fids
            
        Returns:
            Number of intersections created
        """
        intersection_count = 0
        lane_connector_count = 0
        
        for group in overlapping_groups:
            # Get geometries of all overlapping lanes
            lane_geoms = [geom for fid, geom in lanes if fid in group]
            
            # Create intersection as union of overlapping areas
            intersection_geom = unary_union(lane_geoms)
            
            # Encode as WKB with GeoPackage header
            intersection_wkb = self._encode_geometry_with_header(intersection_geom)
            
            # Insert intersection
            self.cursor.execute("""
                INSERT INTO intersections (geom, creator_id, name)
                VALUES (?, 'core2nuplan', NULL)
            """, (intersection_wkb,))
            intersection_fid = self.cursor.lastrowid
            intersection_count += 1
            
            # Convert overlapping lanes to lane_connectors
            # This prevents get_one_map_object from returning multiple lanes at intersections
            for lane_fid in group:
                if self._convert_lane_to_connector(lane_fid, intersection_fid, group):
                    self.converted_lane_fids.add(lane_fid)
                    lane_connector_count += 1
        
        #if lane_connector_count > 0:
            #print(f"  Converted {lane_connector_count} overlapping lanes to lane_connectors")
        
        # Move roadblocks with only lane_connectors to lane_group_connectors
        # Invalidate the fallback cache first — lanes_polygons has changed
        self._fallback_lanes_cache = None
        self._create_lane_group_connectors()
        
        # CRITICAL: Fix any lane_connectors that have entry/exit pointing to other lane_connectors
        # This can happen when intersections are processed in an order where a predecessor
        # lane hasn't been converted yet, but gets converted later
        self._fix_invalid_connectivity()
        
        # Remove duplicate lane_connectors (same exit+entry pair) and self-loops
        self._deduplicate_connectors()
        
        return intersection_count
    
    def _encode_geometry_with_header(self, geometry):
        """Encode shapely geometry with GeoPackage header.
        
        Args:
            geometry: Shapely geometry (Polygon or MultiPolygon)
            
        Returns:
            GeoPackage WKB binary data
        """
        # Standard WKB
        std_wkb = shapely_wkb.dumps(geometry, output_dimension=2)
        
        # GeoPackage header
        header = struct.pack('<2B', 0x47, 0x50)  # 'GP' magic
        header += struct.pack('<B', 0)  # version
        header += struct.pack('<B', 0x01)  # flags
        header += struct.pack('<I', 32648)  # SRID = 32648 (UTM Zone 48N)
        
        return header + std_wkb
    
    def _convert_lane_to_connector(self, lane_fid, intersection_fid, lanes_in_intersection):
        """Convert a lane from lanes_polygons to lane_connectors.
        
        This is critical for NuPlan's map API: overlapping lanes at intersections
        must be in lane_connectors (not lanes_polygons) to prevent get_one_map_object
        from returning multiple results.
        
        Args:
            lane_fid: FID of the lane to convert
            intersection_fid: FID of the intersection this lane belongs to
            lanes_in_intersection: Set of all lane FIDs in this intersection
            
        Returns:
            True if conversion succeeded, False otherwise
        """
        # Get lane data
        self.cursor.execute("""
            SELECT geom, lane_group_fid, lane_fid, speed_limit_mps,
                   left_boundary_fid, right_boundary_fid
            FROM lanes_polygons
            WHERE fid = ?
        """, (lane_fid,))
        lane_data = self.cursor.fetchone()
        
        if not lane_data:
            return False
        
        geom, lane_group_fid, lane_id, speed_limit, left_boundary_fid, right_boundary_fid = lane_data
        
        # Get the baseline (centerline) for this lane
        self.cursor.execute("""
            SELECT fid, geom FROM baseline_paths WHERE lane_fid = ?
        """, (lane_fid,))
        baseline_data = self.cursor.fetchone()
        
        if not baseline_data:
            return False
        
        baseline_fid, baseline_geom = baseline_data
        
        # Determine entry/exit connectivity if available
        entry_lane_fid = None
        exit_lane_fid = None
        entry_lane_group_fid = None
        exit_lane_group_fid = None
        
        if self.episode_map and self.lane_idx_to_fid:
            # Find lane index from fid
            lane_idx = None
            for idx, fid in self.lane_idx_to_fid.items():
                if fid == lane_fid:
                    lane_idx = idx
                    break

            if lane_idx is not None and lane_idx < len(self.episode_map.lane_infos):
                # BFS helper: find the nearest non-intersection, non-converted lane
                # by walking through the connectivity graph.  This handles the common
                # case where an intersection lane's immediate neighbor is also inside
                # the same (or another) intersection.
                def _bfs_find(start_idx, direction='predecessors'):
                    """BFS through intersection lanes to find nearest regular lane."""
                    from collections import deque
                    visited = set()
                    queue = deque([start_idx])
                    while queue:
                        cur = queue.popleft()
                        if cur in visited:
                            continue
                        visited.add(cur)
                        if cur >= len(self.episode_map.lane_infos):
                            continue
                        info = self.episode_map.lane_infos[cur]
                        neighbors = getattr(info, direction, None) or []
                        for nb_idx in neighbors:
                            # Always add to BFS queue so we can walk THROUGH
                            # unmapped lanes to reach mapped ones beyond.
                            if nb_idx not in visited:
                                queue.append(nb_idx)
                            # But only return a lane if it's mapped, not in
                            # the current intersection, and not converted.
                            if nb_idx not in self.lane_idx_to_fid:
                                continue
                            nb_fid = self.lane_idx_to_fid[nb_idx]
                            if nb_fid not in lanes_in_intersection and nb_fid not in self.converted_lane_fids:
                                # Found a regular lane – resolve its roadblock
                                rb_fid = None
                                if hasattr(self.episode_map.lane_infos[nb_idx], 'lane_id'):
                                    try:
                                        lid = int(self.episode_map.lane_infos[nb_idx].lane_id)
                                        rb_fid = self.lane_id_to_roadblock_fid.get(lid)
                                    except (ValueError, TypeError):
                                        pass
                                return nb_fid, rb_fid
                    return None, None

                # Search predecessors (entry = source lane in the Python variable sense)
                entry_lane_fid, entry_lane_group_fid = _bfs_find(lane_idx, 'predecessors')

                # Search successors (exit = destination lane in the Python variable sense)
                exit_lane_fid, exit_lane_group_fid = _bfs_find(lane_idx, 'successors')
        
        # When BFS fails, use a REAL lane as fallback instead of sentinel -1.
        # Sentinel -1 causes NuPlan's metric engine to crash with KeyError('-1')
        # when it tries map.get_map_object('-1', ROADBLOCK).
        # Using distributed fallback (different lane per connector) avoids the
        # old "78 outgoing edges from lane 0" super-node problem.
        if entry_lane_fid is None:
            entry_lane_fid, entry_lane_group_fid = self._pick_fallback(lane_fid, offset=0)
        if exit_lane_fid is None:
            exit_lane_fid, exit_lane_group_fid = self._pick_fallback(lane_fid, offset=1)
        if entry_lane_group_fid is None and entry_lane_fid is not None:
            # Resolve lane_group from DB
            self.cursor.execute(
                "SELECT lane_group_fid FROM lanes_polygons WHERE fid = ?",
                (entry_lane_fid,))
            row = self.cursor.fetchone()
            entry_lane_group_fid = row[0] if row else entry_lane_fid
        if exit_lane_group_fid is None and exit_lane_fid is not None:
            self.cursor.execute(
                "SELECT lane_group_fid FROM lanes_polygons WHERE fid = ?",
                (exit_lane_fid,))
            row = self.cursor.fetchone()
            exit_lane_group_fid = row[0] if row else exit_lane_fid
        # Last resort: use connector's own roadblock (creates self-reference
        # but won't crash NuPlan like -1 does)
        if entry_lane_fid is None:
            entry_lane_fid = lane_fid
            entry_lane_group_fid = lane_group_fid
        if exit_lane_fid is None:
            exit_lane_fid = lane_fid
            exit_lane_group_fid = lane_group_fid
        
        # Create lane_connector entry
        # Use the same fid to maintain consistency
        # NOTE: NuPlan convention: exit_lane_fid = source lane (predecessor),
        #       entry_lane_fid = destination lane (successor).
        # The Python variables are named from the *intersection lane's* perspective:
        #   entry_lane_fid (Python) = predecessor = should go into DB exit_lane_fid
        #   exit_lane_fid (Python) = successor = should go into DB entry_lane_fid
        self.cursor.execute("""
            INSERT INTO lane_connectors (
                fid, geom, intersection_fid,
                entry_lane_fid, exit_lane_fid,
                entry_lane_group_fid, exit_lane_group_fid,
                lane_group_connector_fid, speed_limit_mps, creator_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'core2nuplan_intersection')
        """, (lane_fid, baseline_geom, intersection_fid,
               exit_lane_fid, entry_lane_fid,
               exit_lane_group_fid, entry_lane_group_fid,
               lane_group_fid, speed_limit))
        
        # Update baseline_paths to reference lane_connector instead of lane
        # This is how NuPlan distinguishes regular lanes from intersection lanes
        self.cursor.execute("""
            UPDATE baseline_paths
            SET lane_connector_fid = ?, lane_fid = NULL
            WHERE fid = ?
        """, (lane_fid, baseline_fid))
        
        # Create gen_lane_connectors_scaled_width_polygons entry
        # This is required for boundary lookups
        self.cursor.execute("""
            INSERT INTO gen_lane_connectors_scaled_width_polygons (
                geom, baseline_path_fid, lane_connector_fid,
                left_boundary_fid, right_boundary_fid, creator_id
            )
            VALUES (?, ?, ?, ?, ?, 'core2nuplan_intersection')
        """, (geom, baseline_fid, lane_fid, left_boundary_fid, right_boundary_fid))
        
        # Delete from lanes_polygons
        # This prevents duplicate lanes and matches original NuPlan map structure
        self.cursor.execute("DELETE FROM lanes_polygons WHERE fid = ?", (lane_fid,))
        
        return True
    
    def _create_lane_group_connectors(self):
        """Create lane_group_connectors for roadblocks that contain only lane_connectors.
        
        When all lanes in a roadblock are converted to lane_connectors, the roadblock
        becomes a roadblock_connector. NuPlan's map API uses lane_group_connectors
        to represent these connector roadblocks.
        
        CRITICAL: from_lane_group_fid / to_lane_group_fid must reference entries in
        lane_groups_polygons (regular roadblocks), never other lane_group_connectors.
        NuPlan queries: `SELECT * FROM lane_group_connectors WHERE from_lane_group_fid = ?`
        where ? is a lane_groups_polygons.fid.
        """

        # Find roadblocks that have lane_connectors but no regular lanes
        self.cursor.execute("""
            SELECT DISTINCT lg.fid, lg.geom,
                   lg.left_boundary_fid, lg.right_boundary_fid
            FROM lane_groups_polygons lg
            WHERE EXISTS (
                SELECT 1 FROM lane_connectors lc
                WHERE lc.lane_group_connector_fid = lg.fid
            )
            AND NOT EXISTS (
                SELECT 1 FROM lanes_polygons lp
                WHERE lp.lane_group_fid = lg.fid
            )
        """)
        
        roadblock_connectors = self.cursor.fetchall()
        
        for rb_fid, geom, left_boundary_fid, right_boundary_fid in roadblock_connectors:
            # Get intersection_fid from lane_connectors
            self.cursor.execute("""
                SELECT intersection_fid
                FROM lane_connectors
                WHERE lane_group_connector_fid = ?
                LIMIT 1
            """, (rb_fid,))
            
            intersection_result = self.cursor.fetchone()
            intersection_fid = intersection_result[0] if intersection_result else None

            # Derive from/to lane_group_fids by looking at the exit/entry lanes of
            # the lane_connectors that belong to this roadblock, and finding what
            # lane_groups_polygons those lanes belong to.
            # After the swap fix in _convert_lane_to_connector:
            #   DB exit_lane_fid = predecessor lane (source)
            #   DB entry_lane_fid = successor lane (destination)
            # So: from_lane_group_fid = roadblock of exit_lane_fid (predecessor)
            #     to_lane_group_fid = roadblock of entry_lane_fid (successor)
            self.cursor.execute("""
                SELECT DISTINCT lc.exit_lane_fid, lc.entry_lane_fid
                FROM lane_connectors lc
                WHERE lc.lane_group_connector_fid = ?
            """, (rb_fid,))

            from_fid = None
            to_fid = None
            from_edge_fid = None
            to_edge_fid = None

            for exit_lane, entry_lane in self.cursor.fetchall():
                # Find roadblock for exit lane (predecessor) → from_lane_group_fid
                if from_fid is None and exit_lane is not None:
                    self.cursor.execute(
                        "SELECT lane_group_fid FROM lanes_polygons WHERE fid = ?",
                        (exit_lane,))
                    row = self.cursor.fetchone()
                    if row and row[0] is not None:
                        from_fid = row[0]
                        from_edge_fid = exit_lane

                # Find roadblock for entry lane (successor) → to_lane_group_fid
                if to_fid is None and entry_lane is not None:
                    self.cursor.execute(
                        "SELECT lane_group_fid FROM lanes_polygons WHERE fid = ?",
                        (entry_lane,))
                    row = self.cursor.fetchone()
                    if row and row[0] is not None:
                        to_fid = row[0]
                        to_edge_fid = entry_lane

                if from_fid is not None and to_fid is not None:
                    break  # Both resolved

            # Fallback: use a nearby roadblock from lane_groups_polygons
            if from_fid is None:
                fb_lane, fb_group = self._pick_fallback(rb_fid, offset=0)
                if fb_group is not None:
                    from_fid = fb_group
                    from_edge_fid = fb_lane
                else:
                    from_fid = rb_fid
                    from_edge_fid = rb_fid
            if to_fid is None:
                fb_lane, fb_group = self._pick_fallback(rb_fid, offset=1)
                if fb_group is not None:
                    to_fid = fb_group
                    to_edge_fid = fb_lane
                else:
                    to_fid = rb_fid
                    to_edge_fid = rb_fid

            # Insert into lane_group_connectors with the same FID as the roadblock
            self.cursor.execute("""
                INSERT INTO lane_group_connectors (
                    fid, geom, intersection_fid, from_lane_group_fid, to_lane_group_fid,
                    creator_id, from_edge_fid, to_edge_fid,
                    left_boundary_fid, right_boundary_fid
                )
                VALUES (?, ?, ?, ?, ?, 'core2nuplan_intersection', ?, ?, ?, ?)
            """, (rb_fid, geom, intersection_fid, from_fid, to_fid,
                  from_edge_fid, to_edge_fid, left_boundary_fid, right_boundary_fid))
            
            # Delete from lane_groups_polygons
            self.cursor.execute("DELETE FROM lane_groups_polygons WHERE fid = ?", (rb_fid,))
        
        return True
    
    def _fix_invalid_connectivity(self):
        """Fix lane_connectors that have entry/exit pointing to other lane_connectors.
        
        This can occur when intersections are processed in an order where a lane's
        predecessor/successor hasn't been converted yet. After all conversions are done,
        we need to fix any references that point to lane_connectors (which are NOT
        regular lanes and should never appear as exit/entry targets).
        
        Strategy:
          1. Walk the connectivity graph (episode_map) to find a non-converted
             predecessor/successor that still lives in lanes_polygons.
          2. If nothing is found, use distributed fallback to a real lane.
        """

        # Find all lane_connectors whose entry/exit references another lane_connector
        self.cursor.execute('''
            SELECT lc.fid, lc.entry_lane_fid, lc.exit_lane_fid
            FROM lane_connectors AS lc
            WHERE EXISTS (SELECT 1 FROM lane_connectors WHERE fid = lc.entry_lane_fid)
               OR EXISTS (SELECT 1 FROM lane_connectors WHERE fid = lc.exit_lane_fid)
        ''')
        
        invalid_connectors = self.cursor.fetchall()
        if not invalid_connectors:
            return
        
        for conn_fid, entry_fid, exit_fid in invalid_connectors:
            # Find the lane info for this connector
            lane_idx = None
            for idx, fid in self.lane_idx_to_fid.items():
                if fid == conn_fid:
                    lane_idx = idx
                    break
            
            if lane_idx is None or not self.episode_map or lane_idx >= len(self.episode_map.lane_infos):
                # Can't resolve — use fallback for invalid ends
                new_entry = entry_fid
                new_exit = exit_fid
                if entry_fid in self.converted_lane_fids:
                    fb, _ = self._pick_fallback(conn_fid, offset=0)
                    new_entry = fb if fb is not None else entry_fid
                if exit_fid in self.converted_lane_fids:
                    fb, _ = self._pick_fallback(conn_fid, offset=1)
                    new_exit = fb if fb is not None else exit_fid
                if new_entry != entry_fid or new_exit != exit_fid:
                    self.cursor.execute('''
                        UPDATE lane_connectors SET entry_lane_fid = ?, exit_lane_fid = ? WHERE fid = ?
                    ''', (new_entry, new_exit, conn_fid))
                continue
            
            lane_info = self.episode_map.lane_infos[lane_idx]
            
            # --- Fix entry_lane_fid (successor, DB convention after swap) ---
            new_entry_fid = entry_fid
            if entry_fid in self.converted_lane_fids:
                new_entry_fid = None
                if hasattr(lane_info, 'successors') and lane_info.successors:
                    for succ_idx in lane_info.successors:
                        if succ_idx in self.lane_idx_to_fid:
                            succ_fid = self.lane_idx_to_fid[succ_idx]
                            if succ_fid not in self.converted_lane_fids:
                                new_entry_fid = succ_fid
                                break
                if new_entry_fid is None:
                    fb, _ = self._pick_fallback(conn_fid, offset=0)
                    new_entry_fid = fb if fb is not None else entry_fid
            
            # --- Fix exit_lane_fid (predecessor, DB convention after swap) ---
            new_exit_fid = exit_fid
            if exit_fid in self.converted_lane_fids:
                new_exit_fid = None
                if hasattr(lane_info, 'predecessors') and lane_info.predecessors:
                    for pred_idx in lane_info.predecessors:
                        if pred_idx in self.lane_idx_to_fid:
                            pred_fid = self.lane_idx_to_fid[pred_idx]
                            if pred_fid not in self.converted_lane_fids:
                                new_exit_fid = pred_fid
                                break
                if new_exit_fid is None:
                    fb, _ = self._pick_fallback(conn_fid, offset=1)
                    new_exit_fid = fb if fb is not None else exit_fid
            
            if new_entry_fid != entry_fid or new_exit_fid != exit_fid:
                self.cursor.execute('''
                    UPDATE lane_connectors
                    SET entry_lane_fid = ?, exit_lane_fid = ?
                    WHERE fid = ?
                ''', (new_entry_fid, new_exit_fid, conn_fid))

    def _deduplicate_connectors(self):
        """Clean up connectivity issues in lane_connectors and lane_group_connectors.

        Each connector represents a physical lane moved from lanes_polygons,
        so we NEVER delete connectors for cleanup — only UPDATE values.
        Deletion is reserved for true duplicates where the remaining row
        preserves the physical geometry.

        Strategy:
          1. Self-loops (exit==entry): break the loop by redirecting entry to a
             different lane via distributed fallback.
          2. True duplicates (same exit+entry pair): DELETE extras and
             cascade-clean their spatial entries.
        Same logic for lane_group_connectors.
        """

        # ── lane_connectors cleanup ──────────────────────────────────
        # 1. Fix self-loops by redirecting entry to a fallback lane.
        self.cursor.execute("""
            SELECT fid, exit_lane_fid FROM lane_connectors
            WHERE exit_lane_fid = entry_lane_fid
        """)
        for conn_fid, loop_fid in self.cursor.fetchall():
            fb_fid, fb_group = self._pick_fallback(conn_fid, offset=2)
            if fb_fid is not None and fb_fid != loop_fid:
                self.cursor.execute("""
                    UPDATE lane_connectors
                    SET entry_lane_fid = ?, entry_lane_group_fid = ?
                    WHERE fid = ?
                """, (fb_fid, fb_group, conn_fid))

        # 2. Remove true duplicate (exit_lane_fid, entry_lane_fid) pairs.
        #    Keep the row with the smallest fid.
        self.cursor.execute("""
            DELETE FROM lane_connectors
            WHERE fid NOT IN (
                SELECT MIN(fid)
                FROM lane_connectors
                GROUP BY exit_lane_fid, entry_lane_fid
            )
        """)

        # ── CASCADE: clean up orphaned rows from duplicate deletion ──
        self.cursor.execute("""
            DELETE FROM gen_lane_connectors_scaled_width_polygons
            WHERE lane_connector_fid NOT IN (
                SELECT fid FROM lane_connectors
            )
        """)
        self.cursor.execute("""
            DELETE FROM baseline_paths
            WHERE lane_connector_fid IS NOT NULL
              AND lane_connector_fid NOT IN (
                  SELECT fid FROM lane_connectors
              )
        """)
        self.cursor.execute("""
            DELETE FROM intersections
            WHERE fid NOT IN (
                SELECT DISTINCT intersection_fid
                FROM lane_connectors
                WHERE intersection_fid IS NOT NULL
            )
        """)

        # ── lane_group_connectors cleanup ───────────────────────────
        # 1. Fix self-loops by redirecting to_lane_group to a fallback.
        self.cursor.execute("""
            SELECT fid, from_lane_group_fid FROM lane_group_connectors
            WHERE from_lane_group_fid = to_lane_group_fid
        """)
        for lgc_fid, loop_group_fid in self.cursor.fetchall():
            fb_fid, fb_group = self._pick_fallback(lgc_fid, offset=3)
            if fb_group is not None and fb_group != loop_group_fid:
                self.cursor.execute("""
                    UPDATE lane_group_connectors
                    SET to_lane_group_fid = ?, to_edge_fid = ?
                    WHERE fid = ?
                """, (fb_group, fb_fid, lgc_fid))

        # 2. Duplicate (from, to) pairs — keep smallest fid.
        #    BEFORE deleting, remap lane_connectors.lane_group_connector_fid
        #    to the surviving entry.  Without this, routes reference deleted
        #    roadblock connector FIDs → NoneType crash in ego_progress metric.
        self.cursor.execute("""
            SELECT lgc.fid, survivor.min_fid
            FROM lane_group_connectors lgc
            JOIN (
                SELECT MIN(fid) AS min_fid, from_lane_group_fid, to_lane_group_fid
                FROM lane_group_connectors
                GROUP BY from_lane_group_fid, to_lane_group_fid
            ) survivor
              ON lgc.from_lane_group_fid = survivor.from_lane_group_fid
             AND lgc.to_lane_group_fid   = survivor.to_lane_group_fid
            WHERE lgc.fid != survivor.min_fid
        """)
        remap = self.cursor.fetchall()
        for doomed_fid, survivor_fid in remap:
            self.cursor.execute("""
                UPDATE lane_connectors
                SET lane_group_connector_fid = ?
                WHERE lane_group_connector_fid = ?
            """, (survivor_fid, doomed_fid))

        self.cursor.execute("""
            DELETE FROM lane_group_connectors
            WHERE fid NOT IN (
                SELECT MIN(fid)
                FROM lane_group_connectors
                GROUP BY from_lane_group_fid, to_lane_group_fid
            )
        """)

