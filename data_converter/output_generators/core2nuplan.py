# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Core2NuPlan converter - converts CoreContainer to NuPlan database format."""

import os
import sqlite3
import logging
import hashlib
import time
import fcntl
from typing import Tuple, Dict
from dataclasses import dataclass

import numpy as np

from bevad_sim.data_interface.core_container import CoreContainer
from bevad_sim.data_interface.data_types import DynamicAgentType
from data_converter.output_generators.coordinate_transforms import CoordinateTransformer
from data_converter.output_generators.schema.nuplan_schema import NuPlanSchemaBuilder
from data_converter.output_generators.map.map_converter import MapConverter
from data_converter.config.constants import get_city_abbreviation
from data_converter.config.constants import ConversionConstants, CATEGORY_MAPPING, PathConfig

logger = logging.getLogger(__name__)


@dataclass
class ConversionConfig:
    output_path: str
    coordinate_offset: Tuple[float, float] = (0.0, 0.0)
    gps_origin: Tuple[float, float] = ConversionConstants.GPS_ORIGIN_DEFAULT
    map_root: str = None
    map_version: str = PathConfig.MAP_VERSION
    anchor_frame_index: int = None
    
    def __post_init__(self) -> None:
        """Initialize derived attributes."""
        if self.map_root is None:
            self.map_root = os.path.dirname(os.path.abspath(self.output_path))
        else:
            self.map_root = os.path.abspath(self.map_root)


class TokenManager:
    def __init__(self, seed: str) -> None:
        """
        :param seed: String that is unique per database, e.g. its log name. The tokens only depend on the seed and on
                     the order in which they are generated, so converting the same data gives the same tokens.
        """
        self._seed = seed
        self._num_generated = 0
        self._used_tokens: set = set()
        self.log_token = self._generate_token()
        self.lidar_token = self._generate_token()
        self.scene_token = None
        self.category_tokens: Dict[DynamicAgentType, bytes] = {}
        self.track_tokens: Dict[int, bytes] = {}
        self.ego_pose_tokens: list = []
        self.lidar_pc_tokens: list = []
        self.log_name: str = None  # Store log name for unique scene naming
    
    def _generate_token(self) -> bytes:
        # 8 bytes to match the original NuPlan token format.
        # Track all generated tokens to guarantee uniqueness.
        while True:
            digest = hashlib.sha256(f"{self._seed}/{self._num_generated}".encode()).digest()
            self._num_generated += 1
            token = digest[:ConversionConstants.TOKEN_SIZE_BYTES]
            if token not in self._used_tokens:
                self._used_tokens.add(token)
                return token
    
    def get_or_create_category_token(self, agent_type: DynamicAgentType) -> bytes:
        if agent_type not in self.category_tokens:
            self.category_tokens[agent_type] = self._generate_token()
        return self.category_tokens[agent_type]
    
    def get_or_create_track_token(self, track_id: int) -> bytes:
        if track_id not in self.track_tokens:
            self.track_tokens[track_id] = self._generate_token()
        return self.track_tokens[track_id]
    
    def add_ego_pose_token(self) -> bytes:
        token = self._generate_token()
        self.ego_pose_tokens.append(token)
        return token
    
    def add_lidar_pc_token(self) -> bytes:
        token = self._generate_token()
        self.lidar_pc_tokens.append(token)
        return token


class Core2NuPlanConverter:
    def __init__(self, core: CoreContainer, config: ConversionConfig) -> None:
        self.core = core
        self.config = config
        self.conn = None
        
        self.transformer = CoordinateTransformer(
            gps_origin=config.gps_origin,
            utm_zone_epsg=ConversionConstants.UTM_ZONE_EPSG
        )
        self.tokens = TokenManager(seed=self._get_log_name())
        self.lane_id_to_roadblock_fid: Dict[int, int] = {}
    
    def _get_log_name(self) -> str:
        episode_id = self.core.episode_meta.episode_id[0] if self.core.episode_meta.episode_id else "unknown"
        region = self.core.episode_meta.region[0] if self.core.episode_meta.region else "unknown"
        return f"{get_city_abbreviation(region)}_{episode_id}"

    def convert(self) -> None:
        logger.info(f"Starting Core2NuPlan conversion...")
        
        # Remove existing file
        if os.path.exists(self.config.output_path):
            os.remove(self.config.output_path)
        
        # Create database connection
        self.conn = sqlite3.connect(self.config.output_path)
        
        try:
            schema_builder = NuPlanSchemaBuilder(self.conn)
            schema_builder.create_all_tables()
            
            self._convert_map()
            
            self._populate_categories()
            self._populate_log()
            self._populate_lidar_sensor()
            self._populate_ego_poses()
            self._populate_tracks()
            self._populate_scene()
            self._populate_lidar_pc()
            self._update_scene_goal_tokens()
            self._populate_lidar_boxes()
            self._populate_scenario_tags()
            
            # Commit and close
            self.conn.commit()
            logger.info(f"✓ NuPlan database created successfully at: {self.config.output_path}")
            
        finally:
            if self.conn:
                self.conn.close()
    
    def _convert_map(self) -> None:
        if self.core.map_container is None or len(self.core.map_container.maps) == 0:
            raise ValueError("CoreContainer has no map data")
        
        episode_map = self.core.map_container.maps[0]
        map_name = self.core.episode_meta.region[0] if self.core.episode_meta.region else "custom"
        
        # Create map directory
        map_dir = os.path.join(self.config.map_root, map_name, self.config.map_version)
        os.makedirs(map_dir, exist_ok=True)
        map_file = os.path.join(map_dir, "map.gpkg")
        lock_file = os.path.join(map_dir, ".map_creation.lock")
        
        # Use file-based locking to prevent concurrent map creation in multiprocessing
        lock_fd = None
        try:
            # Try to acquire exclusive lock (create lock file if it doesn't exist)
            lock_fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o644)
            
            # Try to get lock with timeout (wait up to 300 seconds)
            max_wait = 300
            wait_time = 0
            while wait_time < max_wait:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break  # Lock acquired
                except IOError:
                    # Lock held by another process, wait
                    time.sleep(1)
                    wait_time += 1
            else:
                raise TimeoutError(f"Could not acquire map creation lock after {max_wait}s")
            
            # Now we have the lock, check if map already exists
            if os.path.exists(map_file):
                # Validate that map file is complete by checking for required tables
                try:
                    test_conn = sqlite3.connect(map_file)
                    test_cursor = test_conn.cursor()
                    test_cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='baseline_paths'")
                    if test_cursor.fetchone():
                        logger.info(f"Map already exists, loading lane-to-roadblock mappings: {map_file}")
                        # CRITICAL FIX: Load lane_id_to_roadblock_fid from existing map
                        # This mapping is essential for route generation in all episodes!
                        # Without it, episodes fail with "Could not find any lanes/connectors"
                        test_cursor.execute("""
                            SELECT fid, lane_group_fid 
                            FROM lanes_polygons 
                            WHERE fid IS NOT NULL AND lane_group_fid IS NOT NULL
                        """)
                        self.lane_id_to_roadblock_fid = {row[0]: row[1] for row in test_cursor.fetchall()}
                        test_conn.close()
                        logger.info(f"✓ Loaded {len(self.lane_id_to_roadblock_fid)} lane-to-roadblock mappings from existing map")
                        return
                    test_conn.close()
                    # Map file exists but is incomplete, delete it
                    logger.warning(f"Incomplete map file detected, recreating: {map_file}")
                    os.remove(map_file)
                except Exception as e:
                    # Corrupted map file, delete it
                    logger.warning(f"Corrupted map file detected ({str(e)}), recreating: {map_file}")
                    if os.path.exists(map_file):
                        os.remove(map_file)
            
            # Convert map to GeoPackage format (while holding lock)
            map_converter = MapConverter(
                episode_map=episode_map,
                output_path=map_file,
                map_name=map_name,
                origin_offset=self.config.coordinate_offset,
                gps_origin=self.config.gps_origin,
                map_root=self.config.map_root
            )
            map_converter.convert(map_version=self.config.map_version)
            
            self.lane_id_to_roadblock_fid = map_converter.lane_id_to_roadblock_fid
            logger.info(f"Map created successfully at: {map_file}")
            
        finally:
            # Always release lock
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
                except:
                    pass
    
    def _populate_categories(self) -> None:
        cursor = self.conn.cursor()
        
        for agent_type_int, name in CATEGORY_MAPPING.items():
            agent_type = DynamicAgentType(agent_type_int)
            token = self.tokens.get_or_create_category_token(agent_type)
            cursor.execute("""
                INSERT INTO category (token, name, description)
                VALUES (?, ?, ?)
            """, (token, name, f"Category for {name}"))
        
        self.conn.commit()
    
    def _populate_log(self) -> None:
        cursor = self.conn.cursor()
        
        region = self.core.episode_meta.region[0] if self.core.episode_meta.region else "unknown"
        log_name = self._get_log_name()
        
        timestamp_us = ConversionConstants.DEFAULT_TIMESTAMP_BASE * ConversionConstants.MICROSECONDS_PER_SECOND
        
        if self.core.step_meta.timestamps is not None and self.core.step_meta.timestamps.size > 0:
            first_timestamp = float(self.core.step_meta.timestamps[0, 0])
            timestamp_us = int((1704067200 + first_timestamp) * 1_000_000)
        
        map_name_for_db = region if region else "sg-one-north"
        
        # Store log_name for use in scene naming
        self.tokens.log_name = log_name
        
        cursor.execute("""
            INSERT INTO log (token, vehicle_name, date, timestamp, logfile, location, map_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            self.tokens.log_token,
            "core_vehicle",
            "2024-01-01",
            timestamp_us,
            log_name,
            region,
            map_name_for_db
        ))
        
        self.conn.commit()
    
    def _populate_lidar_sensor(self):
        """Populate lidar sensor table."""
        cursor = self.conn.cursor()
        
        translation = np.array([0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        
        cursor.execute("""
            INSERT INTO lidar (token, log_token, channel, model, translation, rotation)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            self.tokens.lidar_token,
            self.tokens.log_token,
            "MergedPointCloud",
            "core_lidar",
            translation,
            rotation
        ))
        
        self.conn.commit()
    
    def _populate_ego_poses(self):
        """Populate ego_pose table from odometry or world_state."""
        from data_converter.output_generators.db.populators.ego_pose_populator import EgoPosePopulator
        
        populator = EgoPosePopulator(
            conn=self.conn,
            transformer=self.transformer,
            tokens=self.tokens,
            coordinate_offset=self.config.coordinate_offset
        )
        populator.populate(self.core)
    
    def _populate_tracks(self):
        """Populate track table with unique agents."""
        from data_converter.output_generators.db.populators.track_populator import TrackPopulator
        
        populator = TrackPopulator(
            conn=self.conn,
            tokens=self.tokens,
            category_map=CATEGORY_MAPPING
        )
        populator.populate(self.core)
    
    def _populate_scene(self):
        """Populate scene table."""
        from data_converter.output_generators.db.populators.track_populator import ScenePopulator
        
        populator = ScenePopulator(
            conn=self.conn,
            tokens=self.tokens,
            lane_id_to_roadblock_fid=self.lane_id_to_roadblock_fid,
            map_root=self.config.map_root,
            map_version=self.config.map_version
        )
        populator.populate(self.core)
    
    def _populate_lidar_pc(self):
        """Populate lidar_pc table."""
        from data_converter.output_generators.db.populators.track_populator import LidarPCPopulator
        
        populator = LidarPCPopulator(
            conn=self.conn,
            tokens=self.tokens
        )
        populator.populate(self.core)
    
    def _update_scene_goal_tokens(self):
        """Update scene goal tokens to point to last ego_pose."""
        if not self.tokens.ego_pose_tokens:
            return
        
        cursor = self.conn.cursor()
        # Use the last ego_pose token instead of lidar_pc token
        goal_token = self.tokens.ego_pose_tokens[-1]
        
        cursor.execute("UPDATE scene SET goal_ego_pose_token = ?", (goal_token,))
        self.conn.commit()
    
    def _populate_lidar_boxes(self):
        """Populate lidar_box table with agent detections."""
        from data_converter.output_generators.db.populators.track_populator import LidarBoxPopulator
        
        populator = LidarBoxPopulator(
            conn=self.conn,
            transformer=self.transformer,
            tokens=self.tokens
        )
        populator.populate(self.core)
    
    def _populate_scenario_tags(self):
        """Populate scenario_tag table."""
        from data_converter.output_generators.db.populators.track_populator import ScenarioTagPopulator
        
        populator = ScenarioTagPopulator(
            conn=self.conn,
            tokens=self.tokens,
            anchor_frame_index=self.config.anchor_frame_index
        )
        populator.populate(self.core)


# Main execution function
def convert_core_to_nuplan(core: CoreContainer, 
                          output_path: str,
                          coordinate_offset: Tuple[float, float] = (0.0, 0.0),
                          gps_origin: Tuple[float, float] = (0.0, 105.0),
                          map_root: str = None,
                          map_version: str = "1.0.0",
                          anchor_frame_index: int = None) -> None:
    """Convert CoreContainer to NuPlan database format.
    
    Args:
        core: CoreContainer with episode data (expected at 20Hz)
        output_path: Path where the .db file will be created
        coordinate_offset: (x_offset, y_offset) for coordinate alignment
        gps_origin: (latitude, longitude) GPS origin
        map_root: Root directory for map files
        map_version: Map version string
        anchor_frame_index: Frame index for t0 (current time)
    """
    config = ConversionConfig(
        output_path=output_path,
        coordinate_offset=coordinate_offset,
        gps_origin=gps_origin,
        map_root=map_root,
        map_version=map_version,
        anchor_frame_index=anchor_frame_index
    )
    
    converter = Core2NuPlanConverter(core, config)
    converter.convert()

