# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Database populators for NuPlan conversion.

This module contains populator classes for various NuPlan database tables.
Each populator is responsible for extracting data from CoreContainer and
inserting it into the appropriate database table.

Architecture Note:
- These populators are extracted from the original monolithic Core2NuPlanDB class
- Each populator has a single responsibility (one table or related tables)
- Populators use dependency injection (receive conn, tokens, etc.)
- This makes them independently testable and maintainable
"""

from enum import IntEnum
import numpy as np
import logging
import os

from data_converter.config.constants import ConversionConstants

logger = logging.getLogger(__name__)

# Import constants for roadblock selection
CONSTANTS = ConversionConstants()


class DynamicAgentType(IntEnum):
    """Enumeration of dynamic agent types in autonomous driving scenarios."""

    UNKNOWN = 1

    VEHICLE = 2
    LARGE_VEHICLE = 3

    CYCLIST = 4
    MOTORCYCLIST = 5

    PEDESTRIAN = 6
    ANIMAL = 7

    BACKGROUND = 8
    STATIC = 9
    CONSTRUCTION = 10
    BARRIER = 11
    TRAFFIC_CONE = 12

class TrackPopulator:
    """Populates track table with unique agents."""
    
    def __init__(self, conn, tokens, category_map):
        self.conn = conn
        self.tokens = tokens
        self.category_map = category_map
    
    def populate(self, core):
        """Extract unique tracks from world_state and populate table."""
        cursor = self.conn.cursor()
        ws = core.world_state
        
        if ws is None or ws.track_id is None:
            return
        
        # Extract ego_id to filter it out (ego is handled separately via ego_pose table)
        ego_id = None
        if ws.ego_id is not None and len(ws.ego_id) > 0:
            ego_id = int(ws.ego_id[0])
        
        # Track which track tokens we've seen (handle track_id reuse)
        track_token_info = {}
        
        # Iterate frame-by-frame to properly detect track_id reuse
        for t in range(ws.shape[1]):
            for idx in range(ws.shape[2]):
                if ws.is_valid[0, t, idx] < 0.5:
                    continue
                
                track_id = int(ws.track_id[0, t, idx])
                if track_id <= 0:
                    continue
                
                # Skip ego agent (handled separately in ego_pose table)
                if ego_id is not None and track_id == ego_id:
                    continue
                
                # Get track token
                track_token = self.tokens.get_or_create_track_token(track_id)
                
                # If we haven't seen this track_token yet, record its info
                if track_token not in track_token_info:
                    category = int(ws.category[0, t, idx]) if ws.category is not None else 0
                    extent = ws.extent[0, t, idx] if ws.extent is not None else np.zeros(3)
                    
                    # NuPlan convention: extent[0]=length, extent[1]=width, extent[2]=height
                    # Match NuPlanExtractor's reverse mapping
                    track_token_info[track_token] = {
                        'category': category,
                        'width': float(extent[1]),   # extent[1] = width
                        'length': float(extent[0]),  # extent[0] = length
                        'height': float(extent[2])   # extent[2] = height
                    }
        
        # Now create track table entries for all unique track tokens
        for track_token, info in track_token_info.items():
            try:
                agent_type = DynamicAgentType(info['category'])
            except ValueError:
                agent_type = DynamicAgentType.UNKNOWN
            
            category_token = self.tokens.get_or_create_category_token(agent_type)
            
            cursor.execute("""
                INSERT INTO track (token, category_token, width, length, height)
                VALUES (?, ?, ?, ?, ?)
            """, (track_token, category_token, info['width'], info['length'], info['height']))
        
        self.conn.commit()


class ScenePopulator:
    """Populates scene table with routing information.
    
    NuPlan requires at least 5 scenes for scenario extraction to work.
    Each scene contains routing information (roadblock IDs) that define
    the planned path through the map.
    
    Critical Logic:
    1. Filters roadblocks to only include those with actual lanes
    2. Reorders roadblocks so ego's starting roadblock comes first
    3. Creates 5 scenes (NuPlan requirement for valid scenario extraction)
    4. Links scenes to goal poses for trajectory planning
    """
    
    def __init__(self, conn, tokens, lane_id_to_roadblock_fid, map_root, map_version):
        """Initialize scene populator.
        
        Args:
            conn: Database connection
            tokens: TokenManager instance
            lane_id_to_roadblock_fid: Mapping from lane IDs to roadblock FIDs
            map_root: Root directory for map files
            map_version: Map version string
        """
        self.conn = conn
        self.tokens = tokens
        self.lane_id_to_roadblock_fid = lane_id_to_roadblock_fid
        self.map_root = map_root
        self.map_version = map_version
        self.log_name = tokens.log_name or "unknown"
    
    def populate(self, core):
        """Create scenes with roadblock IDs."""
        import sqlite3
        import glob
        
        cursor = self.conn.cursor()
        
        # Generate route from ego trajectory
        roadblock_ids = ""
        try:
            import pyogrio
            from shapely.geometry import Point, LineString
            import numpy as np

            # Get city name from log to find the correct map
            cursor.execute("SELECT location FROM log WHERE token = ?", (self.tokens.log_token,))
            city_name = cursor.fetchone()
            if city_name:
                city_name = city_name[0]
                
                # Try specific city map first
                map_db_path = f"{self.map_root}/{city_name}/1.0.0/map.gpkg"
                if not os.path.exists(map_db_path):
                    map_db_path = f"{self.map_root}/{city_name}/{self.map_version}/map.gpkg"
                
                if not os.path.exists(map_db_path):
                    logger.warning(f"  Map not found at {map_db_path}, falling back to glob search")
                    map_files = glob.glob(f"{self.map_root}/*/1.0.0/map.gpkg")
                    if not map_files:
                        map_files = glob.glob(f"{self.map_root}/*/{self.map_version}/map.gpkg")
                    if map_files:
                        map_db_path = map_files[0]
                    else:
                        map_db_path = None
            else:
                # Fallback to glob if no city found
                map_files = glob.glob(f"{self.map_root}/*/1.0.0/map.gpkg")
                if not map_files:
                    map_files = glob.glob(f"{self.map_root}/*/{self.map_version}/map.gpkg")
                if map_files:
                    map_db_path = map_files[0]
                else:
                    map_db_path = None

            if map_db_path and os.path.exists(map_db_path):
                # Get ego trajectory (use all poses for accurate lane matching)
                cursor.execute("SELECT x, y FROM ego_pose ORDER BY timestamp")
                ego_poses = cursor.fetchall()
                ego_trajectory = LineString(ego_poses)
                
                # Calculate ego heading at each pose (angle from consecutive positions)
                ego_headings = []
                for i in range(len(ego_poses)):
                    if i == len(ego_poses) - 1:
                        # Use previous heading for last pose
                        ego_headings.append(ego_headings[-1] if ego_headings else 0.0)
                    else:
                        dx = ego_poses[i+1][0] - ego_poses[i][0]
                        dy = ego_poses[i+1][1] - ego_poses[i][1]
                        heading = np.arctan2(dy, dx)
                        ego_headings.append(heading)

                # Load regular lanes_polygons with baseline_paths for direction
                lanes_gdf = pyogrio.read_dataframe(map_db_path, layer='lanes_polygons', fid_as_index=True)
                lanes_gdf_with_group = pyogrio.read_dataframe(map_db_path, layer='lanes_polygons', 
                                                                columns=['lane_group_fid'], fid_as_index=True)
                
                # Load baseline_paths to get lane directions
                baseline_gdf = pyogrio.read_dataframe(map_db_path, layer='baseline_paths', fid_as_index=True)
                baseline_with_lane = pyogrio.read_dataframe(map_db_path, layer='baseline_paths',
                                                            columns=['lane_fid'], fid_as_index=True)
                
                # Load lane_connectors (intersection lanes)
                try:
                    connectors_gdf = pyogrio.read_dataframe(map_db_path, layer='lane_connectors', fid_as_index=True)
                    connectors_gdf_with_group = pyogrio.read_dataframe(map_db_path, layer='lane_connectors',
                                                                       columns=['lane_group_connector_fid'], fid_as_index=True)
                    has_connectors = True
                except Exception:
                    has_connectors = False

                def calculate_direction_alignment(lane_geom, ego_poses_in_lane, ego_headings_in_lane):
                    """Calculate how well a lane's direction aligns with ego's heading.
                    
                    Returns a score between 0 (opposite direction) and 1 (same direction).
                    """
                    if not ego_poses_in_lane:
                        return 0.5  # Neutral score if we can't determine
                    
                    try:
                        # Get lane direction from its centerline geometry
                        lane_coords = list(lane_geom.coords)
                        if len(lane_coords) < 2:
                            return 0.5
                        
                        alignment_scores = []
                        for (ego_x, ego_y), ego_heading in zip(ego_poses_in_lane, ego_headings_in_lane):
                            # Find closest segment of lane to this ego pose
                            min_dist = float('inf')
                            closest_segment_heading = None
                            
                            for j in range(len(lane_coords) - 1):
                                seg_start = lane_coords[j]
                                seg_end = lane_coords[j + 1]
                                
                                # Distance from ego pose to segment midpoint
                                mid_x = (seg_start[0] + seg_end[0]) / 2
                                mid_y = (seg_start[1] + seg_end[1]) / 2
                                dist = np.sqrt((ego_x - mid_x)**2 + (ego_y - mid_y)**2)
                                
                                if dist < min_dist:
                                    min_dist = dist
                                    # Calculate segment heading
                                    dx = seg_end[0] - seg_start[0]
                                    dy = seg_end[1] - seg_start[1]
                                    closest_segment_heading = np.arctan2(dy, dx)
                            
                            if closest_segment_heading is not None:
                                # Calculate angular difference (normalized to [0, 1])
                                angle_diff = abs(ego_heading - closest_segment_heading)
                                # Normalize to [0, pi]
                                angle_diff = min(angle_diff, 2 * np.pi - angle_diff)
                                # Convert to alignment score: 1 for same direction, 0 for opposite
                                alignment = 1.0 - (angle_diff / np.pi)
                                alignment_scores.append(alignment)
                        
                        return np.mean(alignment_scores) if alignment_scores else 0.5
                    except Exception:
                        return 0.5

                # Match lanes/connectors that contain ego poses (with small tolerance for GPS noise)
                # Strategy: For each pose, find the closest lane/connector and assign it there
                # This prevents adjacent parallel lanes from being incorrectly selected
                matched_lanes_with_scores = []
                
                # Build list of all lane/connector geometries
                all_lanes = []
                for lane_fid, row in lanes_gdf.iterrows():
                    all_lanes.append(('lane', lane_fid, row.geometry, CONSTANTS.LANE_PROXIMITY_TOLERANCE_M))
                if has_connectors:
                    for conn_fid, row in connectors_gdf.iterrows():
                        all_lanes.append(('connector', conn_fid, row.geometry, CONSTANTS.CONNECTOR_PROXIMITY_TOLERANCE_M))
                
                # For each ego pose, find which lane/connector it belongs to
                pose_to_lane = {}  # pose_index -> (lane_type, lane_fid)
                
                for i, (x, y) in enumerate(ego_poses):
                    pt = Point(x, y)
                    
                    # Find all lanes within tolerance and pick the closest one
                    candidates = []
                    for lane_type, lane_fid, geometry, tolerance in all_lanes:
                        dist = pt.distance(geometry)
                        if geometry.contains(pt) or dist < tolerance:
                            candidates.append((dist, lane_type, lane_fid))
                    
                    # Assign to closest lane
                    if candidates:
                        candidates.sort(key=lambda x: x[0])  # Sort by distance
                        _, closest_type, closest_fid = candidates[0]
                        pose_to_lane[i] = (closest_type, closest_fid)
                
                # Now count poses per lane/connector
                lane_poses = {}  # (lane_type, lane_fid) -> list of (pose_index, x, y, heading)
                for i, (lane_type, lane_fid) in pose_to_lane.items():
                    key = (lane_type, lane_fid)
                    if key not in lane_poses:
                        lane_poses[key] = []
                    lane_poses[key].append((i, ego_poses[i][0], ego_poses[i][1], ego_headings[i]))
                
                # Process each lane with assigned poses
                for (lane_type, lane_fid), poses_data in lane_poses.items():
                    if lane_type == 'lane':
                        # Get lane geometry and baseline for direction calculation
                        lane_geom = lanes_gdf.loc[lane_fid].geometry
                        
                        baseline_fid = None
                        for bl_fid, bl_row in baseline_with_lane.iterrows():
                            if bl_row['lane_fid'] == lane_fid:
                                baseline_fid = bl_fid
                                break
                        
                        if baseline_fid is not None and baseline_fid in baseline_gdf.index:
                            lane_centerline = baseline_gdf.loc[baseline_fid].geometry
                        else:
                            lane_centerline = None
                    else:  # connector
                        lane_geom = connectors_gdf.loc[lane_fid].geometry
                        lane_centerline = lane_geom
                    
                    # Extract poses and headings
                    ego_poses_in_lane = [(x, y) for _, x, y, _ in poses_data]
                    ego_headings_in_lane = [h for _, _, _, h in poses_data]
                    ego_indices_in_lane = [idx for idx, _, _, _ in poses_data]
                    
                    # Calculate alignment score
                    if lane_centerline is not None:
                        alignment_score = calculate_direction_alignment(
                            lane_centerline, ego_poses_in_lane, ego_headings_in_lane
                        )
                    else:
                        alignment_score = 0.5
                    
                    # Count exact containment
                    n_exact_containment = sum(1 for _, x, y, _ in poses_data if lane_geom.contains(Point(x, y)))
                    
                    entry_position = min(ego_indices_in_lane)
                    matched_lanes_with_scores.append((
                        entry_position, lane_type, lane_fid, len(ego_poses_in_lane), 
                        alignment_score, n_exact_containment
                    ))
                
                # Sort by entry position first
                matched_lanes_with_scores.sort(key=lambda x: x[0])
                
                # Filter overlapping lanes: keep only the best-aligned lane when they share many poses
                # Two lanes are considered overlapping if they share >70% of their poses
                filtered_lanes = []
                used_lanes = set()
                
                for entry_pos, lane_type, lane_fid, n_poses, alignment, n_contained in matched_lanes_with_scores:
                    lane_key = (lane_type, lane_fid)
                    if lane_key in used_lanes:
                        continue
                    
                    # Find all lanes that significantly overlap with this one
                    overlapping = [(entry_pos, lane_type, lane_fid, n_poses, alignment, n_contained)]
                    
                    # Get the pose indices for current lane
                    if lane_type == 'lane':
                        current_geom = lanes_gdf.loc[lane_fid].geometry
                    else:
                        current_geom = connectors_gdf.loc[lane_fid].geometry
                    
                    current_pose_indices = set()
                    for i, (x, y) in enumerate(ego_poses):
                        pt = Point(x, y)
                        tolerance = CONSTANTS.CONNECTOR_PROXIMITY_TOLERANCE_M if lane_type == 'connector' else CONSTANTS.LANE_PROXIMITY_TOLERANCE_M
                        if current_geom.contains(pt) or pt.distance(current_geom) < tolerance:
                            current_pose_indices.add(i)
                    
                    # Check other lanes for significant overlap
                    for other_entry, other_type, other_fid, other_n_poses, other_align, other_contained in matched_lanes_with_scores:
                        other_key = (other_type, other_fid)
                        if other_key == lane_key or other_key in used_lanes:
                            continue
                        
                        # Get pose indices for other lane
                        if other_type == 'lane':
                            other_geom = lanes_gdf.loc[other_fid].geometry
                        else:
                            other_geom = connectors_gdf.loc[other_fid].geometry
                        
                        other_pose_indices = set()
                        for i, (x, y) in enumerate(ego_poses):
                            pt = Point(x, y)
                            tolerance = CONSTANTS.CONNECTOR_PROXIMITY_TOLERANCE_M if other_type == 'connector' else CONSTANTS.LANE_PROXIMITY_TOLERANCE_M
                            if other_geom.contains(pt) or pt.distance(other_geom) < tolerance:
                                other_pose_indices.add(i)
                        
                        # Calculate overlap ratio
                        if current_pose_indices and other_pose_indices:
                            shared = len(current_pose_indices & other_pose_indices)
                            min_poses = min(len(current_pose_indices), len(other_pose_indices))
                            overlap_ratio = shared / min_poses if min_poses > 0 else 0
                            
                            if overlap_ratio > CONSTANTS.LANE_OVERLAP_THRESHOLD:
                                overlapping.append((other_entry, other_type, other_fid, other_n_poses, other_align, other_contained))
                                used_lanes.add(other_key)
                    
                    # Select the best lane from overlapping group
                    # Priority: 1) Most exactly contained poses, 2) Best alignment, 3) Most total poses
                    best_lane = max(overlapping, key=lambda x: (x[5], x[4], x[3]))
                    filtered_lanes.append(best_lane)
                    used_lanes.add((best_lane[1], best_lane[2]))
                
                # Get unique roadblock FIDs, preserving trajectory order
                roadblock_fids_ordered = []
                for entry_pos, lane_type, lane_fid, n_poses, alignment, n_contained in filtered_lanes:
                    if lane_type == 'lane':
                        roadblock_fid = int(lanes_gdf_with_group.loc[lane_fid, 'lane_group_fid'])
                    else:  # connector
                        roadblock_fid = int(connectors_gdf_with_group.loc[lane_fid, 'lane_group_connector_fid'])
                    
                    if roadblock_fid not in roadblock_fids_ordered:
                        roadblock_fids_ordered.append(roadblock_fid)

                if roadblock_fids_ordered:
                    roadblock_ids = " ".join(map(str, roadblock_fids_ordered))
                else:
                    raise ValueError("Could not find any lanes/connectors along ego trajectory")
        except Exception as e:
            raise ValueError(f"Could not generate route from ego trajectory: {e}")

        # Create 5 scenes (NuPlan requirement)
        num_scenes = 5
        
        for scene_idx in range(num_scenes):
            scene_token = self.tokens._generate_token()
            # Include log_name to ensure globally unique scene names across all DB files
            scene_name = f"{self.log_name}_scene-{scene_idx+1:04d}"
            
            # Use last ego_pose token as goal (NOT lidar_pc!)
            goal_token = self.tokens.ego_pose_tokens[-1] if self.tokens.ego_pose_tokens else None
            
            cursor.execute("""
                INSERT INTO scene (token, log_token, name, goal_ego_pose_token, roadblock_ids)
                VALUES (?, ?, ?, ?, ?)
            """, (scene_token, self.tokens.log_token, scene_name, goal_token, roadblock_ids))
            
            # Store middle scene token for lidar_pc population
            if scene_idx == 2:
                self.tokens.scene_token = scene_token
        
        self.conn.commit()


class LidarPCPopulator:
    """Populates lidar_pc table."""
    
    def __init__(self, conn, tokens):
        self.conn = conn
        self.tokens = tokens
    
    def populate(self, core):
        """Create lidar_pc entries linked to ego poses."""
        cursor = self.conn.cursor()
        
        num_frames = len(self.tokens.ego_pose_tokens)
        timestamps_relative = np.arange(num_frames) * 0.05
        
        cursor.execute("SELECT timestamp FROM log WHERE token = ?", (self.tokens.log_token,))
        result = cursor.fetchone()
        base_timestamp_s = result[0] / 1_000_000 if result else 1704067200
        
        # Use the scene_token set during scene population
        scene_token = self.tokens.scene_token
        
        for t, ego_pose_token in enumerate(self.tokens.ego_pose_tokens):
            token = self.tokens.add_lidar_pc_token()
            
            # Handle prev_token to avoid NuPlan bug (frame 0 points to itself, not NULL)
            prev_token = token if t == 0 else self.tokens.lidar_pc_tokens[t - 1]
            next_token = None  # Will be updated in the next iteration
            
            timestamp_us = int((base_timestamp_s + timestamps_relative[t]) * 1_000_000)
            
            cursor.execute("""
                INSERT INTO lidar_pc (token, next_token, prev_token, ego_pose_token, lidar_token, scene_token, filename, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (token, next_token, prev_token, ego_pose_token, self.tokens.lidar_token, scene_token, f"core_pc_{t:06d}.bin", timestamp_us))
            
            # Update previous lidar_pc's next_token to point to current token
            if t > 0:
                cursor.execute("UPDATE lidar_pc SET next_token = ? WHERE token = ?", 
                             (token, self.tokens.lidar_pc_tokens[t - 1]))
        
        self.conn.commit()


class LidarBoxPopulator:
    """Populates lidar_box table with agent detections.
    
    Converts world_state agent data into NuPlan's lidar_box format.
    Each box represents a detected agent at a specific timestep with:
    - 3D bounding box (position, dimensions, orientation)
    - Velocity vector
    - Links to previous/next detections of the same agent (track continuity)
    
    Note: All numeric values must be Python floats (not numpy types) to avoid
    SQLite BLOB serialization issues.
    """
    
    def __init__(self, conn, transformer, tokens):
        """Initialize lidar box populator.
        
        Args:
            conn: Database connection
            transformer: CoordinateTransformer instance
            tokens: TokenManager instance
        """
        self.conn = conn
        self.transformer = transformer
        self.tokens = tokens
    
    def populate(self, core):
        """Create lidar boxes from world_state."""
        cursor = self.conn.cursor()
        ws = core.world_state
        
        if ws is None or ws.track_id is None:
            return
        
        # Extract ego_id to filter it out (ego is handled separately via ego_pose table)
        ego_id = None
        if ws.ego_id is not None and len(ws.ego_id) > 0:
            ego_id = int(ws.ego_id[0])
        
        prev_boxes = {}
        
        for t in range(ws.shape[1]):
            current_boxes = {}
            
            for idx in range(ws.shape[2]):
                if ws.is_valid[0, t, idx] < 0.5:
                    continue
                
                track_id = int(ws.track_id[0, t, idx])
                if track_id <= 0:
                    continue
                
                # Skip ego agent (handled separately in ego_pose table)
                if ego_id is not None and track_id == ego_id:
                    continue
                
                # Extract pose and velocity
                transform = ws.transform[0, t, idx]
                dynamics = ws.dynamics[0, t, idx] if ws.dynamics is not None else np.zeros(9)
                extent = ws.extent[0, t, idx] if ws.extent is not None else np.zeros(3)
                
                x, y, z = transform[0, 3], transform[1, 3], transform[2, 3]
                utm_x, utm_y = self.transformer.local_to_utm(x, y)
                
                # Calculate yaw from rotation matrix
                R = transform[:3, :3]
                yaw = np.arctan2(R[1, 0], R[0, 0])
                
                box_token = self.tokens._generate_token()
                track_token = self.tokens.get_or_create_track_token(track_id)
                lidar_pc_token = self.tokens.lidar_pc_tokens[t]
                
                prev_token = prev_boxes.get(track_id)
                current_boxes[track_id] = box_token
                
                # NuPlan convention: extent[0]=length, extent[1]=width, extent[2]=height
                # Match NuPlanExtractor's reverse mapping
                cursor.execute("""
                    INSERT INTO lidar_box (
                        token, lidar_pc_token, track_token, next_token, prev_token,
                        x, y, z, width, length, height, vx, vy, vz, yaw, confidence
                    )
                    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0)
                """, (
                    box_token, lidar_pc_token, track_token, prev_token,
                    float(utm_x), float(utm_y), float(z), 
                    float(extent[1]), float(extent[0]), float(extent[2]),  # Swap: width=extent[1], length=extent[0]
                    float(dynamics[0]), float(dynamics[1]), float(dynamics[2]), float(yaw)
                ))
                
                if prev_token:
                    cursor.execute("UPDATE lidar_box SET next_token = ? WHERE token = ?", (box_token, prev_token))
            
            prev_boxes = current_boxes
        
        self.conn.commit()


class ScenarioTagPopulator:
    """Populates scenario_tag table."""
    
    def __init__(self, conn, tokens, anchor_frame_index):
        self.conn = conn
        self.tokens = tokens
        self.anchor_frame_index = anchor_frame_index
    
    def populate(self, core):
        """Create scenario tag at anchor frame."""
        cursor = self.conn.cursor()
        
        if core.episode_meta.scenario_type and len(self.tokens.lidar_pc_tokens) > 0:
            total_frames = len(self.tokens.lidar_pc_tokens)
            
            if self.anchor_frame_index is None:
                anchor_idx = min(80, total_frames - 1)
            else:
                anchor_idx = min(self.anchor_frame_index, total_frames - 1)
            
            lidar_pc_token = self.tokens.lidar_pc_tokens[anchor_idx]
            scenario_type = core.episode_meta.scenario_type[0]
            tag_token = self.tokens._generate_token()
            
            cursor.execute("""
                INSERT INTO scenario_tag (token, lidar_pc_token, type, agent_track_token)
                VALUES (?, ?, ?, NULL)
            """, (tag_token, lidar_pc_token, scenario_type))
        else:
            logger.debug(f"Skipping scenario_tag creation - "
                  f"scenario_type={core.episode_meta.scenario_type}, "
                  f"lidar_pc_tokens={len(self.tokens.lidar_pc_tokens)}")
        
        self.conn.commit()
