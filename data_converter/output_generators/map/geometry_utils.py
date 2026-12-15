# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Geometry utilities for map conversion with GeoPackage WKB encoding.

This module provides map-specific geometry encoding that includes:
- UTM coordinate conversion for spatial consistency with ego poses
- GeoPackage WKB headers with proper SRID
- Point filtering and validation
"""

import struct
import sqlite3
import numpy as np
from typing import Tuple
from shapely.geometry import LineString, Polygon, Point
from shapely import wkb as shapely_wkb
from pyproj import Transformer


class MapGeometryEncoder:
    """Encodes geometries to GeoPackage WKB format with UTM coordinates."""
    
    def __init__(self, gps_origin: Tuple[float, float], origin_offset: Tuple[float, float] = (0.0, 0.0)):
        """Initialize geometry encoder.
        
        Args:
            gps_origin: (latitude, longitude) GPS origin for UTM conversion
            origin_offset: (x, y) offset to subtract from local coordinates
        """
        self.gps_origin = gps_origin
        self.origin_offset = origin_offset
        
        # Create UTM transformer
        self.transformer = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)
        self.utm_origin_x, self.utm_origin_y = self.transformer.transform(
            gps_origin[1], gps_origin[0]
        )
        
        # SRID for UTM Zone 48N (used in Singapore and compatible with NuPlan)
        self.srid = 32648
    
    def _create_gpkg_header(self, srid: int = None) -> bytes:
        """Create GeoPackage binary header.
        
        Args:
            srid: Spatial reference system ID (default: UTM Zone 48N)
            
        Returns:
            8-byte GeoPackage header
        """
        if srid is None:
            srid = self.srid
        
        header = b'GP'  # Magic number
        header += struct.pack('B', 0)  # Version 0
        header += struct.pack('B', 0x01)  # Flags: binary=0, empty=0, envelope=00, little-endian=1
        header += struct.pack('<I', srid)  # SRID
        
        return header
    
    def _local_to_utm(self, points: np.ndarray) -> np.ndarray:
        """Convert local meter coordinates to UTM.
        
        Args:
            points: Nx2 array of [x_meters, y_meters] in local coordinates
            
        Returns:
            Nx2 array of [x_utm, y_utm]
        """
        # Apply origin offset
        adjusted = points.copy()
        adjusted[:, 0] -= self.origin_offset[0]
        adjusted[:, 1] -= self.origin_offset[1]
        
        # Convert to UTM
        utm_points = np.column_stack([
            adjusted[:, 0] + self.utm_origin_x,
            adjusted[:, 1] + self.utm_origin_y
        ])
        
        return utm_points
    
    def _filter_valid_points(self, points: np.ndarray) -> np.ndarray:
        """Filter and clean point array.
        
        Args:
            points: Nx4 array [x, y, z, valid] or Nx3 array [x, y, z]
            
        Returns:
            Mx2 array of valid [x, y] points
        """
        # Extract x, y and validate
        if points.shape[1] == 4:
            # Filter by validity flag
            valid_mask = points[:, 3] > 0.5
            xy_points = points[valid_mask, :2]
        else:
            # Use all points
            xy_points = points[:, :2]
        
        return xy_points
    
    def _remove_duplicates(self, points: np.ndarray, min_distance: float = 0.1) -> np.ndarray:
        """Remove consecutive duplicate points.
        
        Args:
            points: Nx2 array of [x, y] coordinates
            min_distance: Minimum distance threshold for keeping points
            
        Returns:
            Filtered Mx2 array
        """
        if len(points) < 2:
            return points
        
        # Calculate distances between consecutive points
        diffs = np.diff(points, axis=0)
        distances = np.sqrt((diffs ** 2).sum(axis=1))
        
        # Keep first point and points that are far enough from previous
        keep_mask = np.concatenate([[True], distances > min_distance])
        filtered = points[keep_mask]
        
        return filtered if len(filtered) >= 2 else points[:2]
    
    def encode_linestring(self, points: np.ndarray, already_utm: bool = False) -> bytes:
        """Encode linestring as GeoPackage WKB in UTM coordinates.
        
        Args:
            points: Nx4 [x, y, z, valid] or Nx3 [x, y, z] or Nx2 [x, y] array
            already_utm: If True, points are already in UTM; otherwise in local meters
            
        Returns:
            GeoPackage WKB binary data
        """
        # Extract and filter points
        xy_points = self._filter_valid_points(points)
        
        # Convert to UTM if needed
        if not already_utm:
            xy_points = self._local_to_utm(xy_points)
        
        # Remove duplicates
        xy_points = self._remove_duplicates(xy_points)
        
        # Ensure at least 2 points
        if len(xy_points) < 2:
            xy_points = np.array([[0, 0], [1.0, 0]])
        
        # Create shapely geometry and encode
        line = LineString(xy_points)
        std_wkb = shapely_wkb.dumps(line, output_dimension=2)
        
        # Add GeoPackage header
        return self._create_gpkg_header() + std_wkb
    
    def encode_polygon(self, points: np.ndarray, already_utm: bool = False) -> bytes:
        """Encode polygon as GeoPackage WKB in UTM coordinates.
        
        Args:
            points: Nx4 [x, y, z, valid] or Nx3 [x, y, z] or Nx2 [x, y] array
            already_utm: If True, points are already in UTM; otherwise in local meters
            
        Returns:
            GeoPackage WKB binary data
        """
        # Extract and filter points
        xy_points = self._filter_valid_points(points)
        
        # Convert to UTM if needed
        if not already_utm:
            xy_points = self._local_to_utm(xy_points)
        
        # Remove duplicate consecutive points (prevents topology errors)
        xy_points = self._remove_duplicates(xy_points)
        
        # Ensure at least 3 points for valid polygon
        if len(xy_points) < 3:
            xy_points = np.array([[0, 0], [1, 0], [0.5, 1], [0, 0]])
        
        # Ensure polygon is closed
        if not np.allclose(xy_points[0], xy_points[-1]):
            xy_points = np.vstack([xy_points, xy_points[0:1]])
        
        # Create shapely geometry and encode
        polygon = Polygon(xy_points)
        std_wkb = shapely_wkb.dumps(polygon, output_dimension=2)
        
        # Add GeoPackage header
        return self._create_gpkg_header() + std_wkb
    
    def encode_point(self, x: float, y: float, already_utm: bool = False) -> bytes:
        """Encode point as GeoPackage WKB in UTM coordinates.
        
        Args:
            x: X coordinate (meters if local, UTM if already_utm=True)
            y: Y coordinate (meters if local, UTM if already_utm=True)
            already_utm: If True, coordinates are in UTM; otherwise in local meters
            
        Returns:
            GeoPackage WKB binary data
        """
        # Convert to UTM if needed
        if not already_utm:
            point_array = np.array([[x, y]])
            utm_points = self._local_to_utm(point_array)
            x_utm, y_utm = utm_points[0]
        else:
            x_utm, y_utm = x, y
        
        # Create shapely geometry and encode
        point = Point(x_utm, y_utm)
        std_wkb = shapely_wkb.dumps(point)
        
        # Add GeoPackage header
        return self._create_gpkg_header() + std_wkb
    
    def encode_shapely_geometry(self, geometry) -> bytes:
        """Encode an existing shapely geometry with GeoPackage header.
        
        Assumes geometry is already in UTM coordinates.
        
        Args:
            geometry: Shapely Polygon, LineString, or Point
            
        Returns:
            GeoPackage WKB binary data
        """
        std_wkb = shapely_wkb.dumps(geometry)
        return self._create_gpkg_header() + std_wkb


class SpatialBoundsCalculator:
    """Calculates and updates spatial bounds for GeoPackage tables."""
    
    def __init__(self, conn):
        """Initialize bounds calculator.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
        self.cursor = conn.cursor()
    
    def extract_bbox(self, wkb_blob: bytes):
        """Extract bounding box from WKB geometry.
        
        Args:
            wkb_blob: WKB geometry blob (with GeoPackage header)
            
        Returns:
            (minx, miny, maxx, maxy) tuple or None if extraction fails
        """
        import struct
        
        try:
            # Skip GeoPackage header (8 bytes: GP + version + flags + SRID)
            offset = 8
            
            # Read WKB endianness
            endian = '<' if wkb_blob[offset] == 1 else '>'
            offset += 1
            
            # Read geometry type
            geom_type = struct.unpack(f'{endian}I', wkb_blob[offset:offset+4])[0]
            offset += 4
            
            # Extract coordinates based on type
            coords = []
            
            if geom_type == 1:  # Point
                x, y = struct.unpack(f'{endian}2d', wkb_blob[offset:offset+16])
                coords = [(x, y)]
            elif geom_type == 2:  # LineString
                num_points = struct.unpack(f'{endian}I', wkb_blob[offset:offset+4])[0]
                offset += 4
                for _ in range(num_points):
                    x, y = struct.unpack(f'{endian}2d', wkb_blob[offset:offset+16])
                    coords.append((x, y))
                    offset += 16
            elif geom_type == 3:  # Polygon
                num_rings = struct.unpack(f'{endian}I', wkb_blob[offset:offset+4])[0]
                offset += 4
                # Only process exterior ring for bbox
                num_points = struct.unpack(f'{endian}I', wkb_blob[offset:offset+4])[0]
                offset += 4
                for _ in range(num_points):
                    x, y = struct.unpack(f'{endian}2d', wkb_blob[offset:offset+16])
                    coords.append((x, y))
                    offset += 16
            else:
                return None
            
            if not coords:
                return None
            
            # Calculate bounding box
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            return (min(xs), min(ys), max(xs), max(ys))
            
        except Exception:
            # Silent failure
            return None
    
    def update_all_bounds(self):
        """Update spatial bounds for all feature tables."""
        # Get all feature tables
        self.cursor.execute("""
            SELECT table_name FROM gpkg_contents WHERE data_type = 'features'
        """)
        
        for (table_name,) in self.cursor.fetchall():
            self._update_table_bounds(table_name)
    
    def _update_table_bounds(self, table_name: str):
        """Update bounds for a specific table.
        
        Args:
            table_name: Name of the feature table
        """
        import sqlite3
        
        try:
            # Calculate bounds from geometry column
            # Note: MbrMinX requires SpatiaLite extension which may not be loaded
            self.cursor.execute(f"""
                SELECT 
                    MIN(MbrMinX(geom)) as min_x,
                    MIN(MbrMinY(geom)) as min_y,
                    MAX(MbrMaxX(geom)) as max_x,
                    MAX(MbrMaxY(geom)) as max_y
                FROM {table_name}
            """)
            
            result = self.cursor.fetchone()
            if result and all(v is not None for v in result):
                min_x, min_y, max_x, max_y = result
                
                # Update gpkg_contents
                self.cursor.execute("""
                    UPDATE gpkg_contents 
                    SET min_x = ?, min_y = ?, max_x = ?, max_y = ?
                    WHERE table_name = ?
                """, (min_x, min_y, max_x, max_y, table_name))
                
        except sqlite3.OperationalError:
            # Table might be empty, have no geometry, or MbrMinX function not available
            pass


class SpatialIndexBuilder:
    """Creates R-tree spatial indexes for GeoPackage tables."""
    
    def __init__(self, conn):
        """Initialize index builder.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
        self.cursor = conn.cursor()
    
    def create_all_indexes(self):
        """Create R-tree indexes for all feature tables."""
        # Get all feature tables
        self.cursor.execute("""
            SELECT table_name FROM gpkg_contents WHERE data_type = 'features'
        """)
        
        for (table_name,) in self.cursor.fetchall():
            self._create_table_index(table_name)
            self._update_feature_count(table_name)
    
    def _update_feature_count(self, table_name: str):
        """Update feature count in gpkg_ogr_contents.
        
        Args:
            table_name: Name of the feature table
        """
        try:
            # Get actual count
            self.cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = self.cursor.fetchone()[0]
            
            # Update gpkg_ogr_contents
            self.cursor.execute("""
                UPDATE gpkg_ogr_contents SET feature_count = ? WHERE table_name = ?
            """, (count, table_name))
        except Exception as e:
            print(f"Warning: Failed to update feature count for {table_name}: {e}")
    
    def _create_table_index(self, table_name: str):
        """Create R-tree index for a specific table.
        
        Args:
            table_name: Name of the feature table
        """
        import sqlite3
        import struct
        
        try:
            # Create R-tree index
            self.cursor.execute(f"""
                CREATE VIRTUAL TABLE rtree_{table_name}_geom USING rtree(
                    id, minx, maxx, miny, maxy
                )
            """)
            
            # Populate R-tree with existing geometries
            # Can't use MbrMinX/MbrMaxX (requires SpatiaLite), so manually extract bounding boxes
            self.cursor.execute(f"SELECT fid, geom FROM {table_name} WHERE geom IS NOT NULL")
            rows = self.cursor.fetchall()
            
            bbox_calc = SpatialBoundsCalculator(self.conn)
            for fid, geom_wkb in rows:
                bbox = bbox_calc.extract_bbox(geom_wkb)
                if bbox:
                    minx, miny, maxx, maxy = bbox
                    self.cursor.execute(f"""
                        INSERT INTO rtree_{table_name}_geom (id, minx, maxx, miny, maxy)
                        VALUES (?, ?, ?, ?, ?)
                    """, (fid, minx, maxx, miny, maxy))
            
            # Register extension in gpkg_extensions
            self.cursor.execute("""
                INSERT INTO gpkg_extensions (table_name, column_name, extension_name, definition, scope)
                VALUES (?, 'geom', 'gpkg_rtree_index', 'http://www.geopackage.org/spec120/#extension_rtree', 'write-only')
            """, (table_name,))
            
        except sqlite3.OperationalError as e:
            # Index creation failed - log warning but continue
            print(f"Warning: Failed to create spatial index for {table_name}: {e}")
            pass
