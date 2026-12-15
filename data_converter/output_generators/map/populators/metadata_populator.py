# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Metadata and empty table population for NuPlan map."""

import sqlite3
import json
import os


class MetadataPopulator:
    """Populates map metadata and ensures all tables have content."""
    
    def __init__(self, conn: sqlite3.Connection, map_name: str, output_path: str):
        """Initialize metadata populator.
        
        Args:
            conn: SQLite database connection
            map_name: Name of the map
            output_path: Path to the map file
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.map_name = map_name
        self.output_path = output_path
    
    def populate_empty_tables(self):
        """Populate empty tables with dummy data to prevent errors."""
        # Add dummy generic_drivable_areas if table is empty
        self.cursor.execute("SELECT COUNT(*) FROM generic_drivable_areas")
        if self.cursor.fetchone()[0] == 0:
            # Create a small dummy polygon
            dummy_wkb = self._create_dummy_polygon_wkb()
            self.cursor.execute("""
                INSERT INTO generic_drivable_areas (geom, creator_id)
                VALUES (?, 'core2nuplan')
            """, (dummy_wkb,))
    
    def create_map_metadata_json(self, map_version: str = "1.0.0") -> str:
        """Create map metadata JSON file.
        
        Args:
            map_version: Map version string
            
        Returns:
            Path to created JSON file
        """
        # Determine map directory
        map_dir = os.path.dirname(self.output_path)
        
        # Create version directory
        version_dir = os.path.join(map_dir, map_version)
        os.makedirs(version_dir, exist_ok=True)
        
        # Create metadata JSON
        metadata = {
            "map_name": self.map_name,
            "map_version": map_version,
            "map_format": "gpkg",
            "map_file": os.path.basename(self.output_path)
        }
        
        json_path = os.path.join(map_dir, f"{map_version}.json")
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return json_path
    
    def _create_dummy_polygon_wkb(self) -> bytes:
        """Create a dummy polygon WKB for empty tables.
        
        Returns:
            GeoPackage WKB binary data
        """
        import struct
        import numpy as np
        from shapely.geometry import Polygon
        from shapely import wkb as shapely_wkb
        
        # Create small dummy polygon
        dummy_points = np.array([[0, 0], [1, 0], [0.5, 1], [0, 0]])
        polygon = Polygon(dummy_points)
        std_wkb = shapely_wkb.dumps(polygon)
        
        # GeoPackage header
        header = b'GP'
        header += struct.pack('B', 0)  # version
        header += struct.pack('B', 0x01)  # flags
        header += struct.pack('<I', 32648)  # SRID
        
        return header + std_wkb
