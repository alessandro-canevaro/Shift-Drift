# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Well-Known Binary (WKB) encoding for GeoPackage geometries.

This module provides unified WKB encoding for geometric primitives
with GeoPackage headers in UTM coordinate system.
"""

import struct
import numpy as np
from typing import Tuple
from shapely.geometry import LineString, Polygon, Point
from shapely import wkb as shapely_wkb


class GeoPackageWKBEncoder:
    """Encodes geometries as WKB with GeoPackage headers.
    
    All geometries are encoded in UTM coordinates (EPSG:32648 by default).
    """
    
    def __init__(self, srid: int = 32648):
        """Initialize WKB encoder.
        
        Args:
            srid: Spatial Reference System Identifier (default: 32648 = UTM Zone 48N)
        """
        self.srid = srid
    
    def encode_point(self, x: float, y: float) -> bytes:
        """Encode a point as WKB with GeoPackage header.
        
        Args:
            x, y: Point coordinates (assumed in UTM)
            
        Returns:
            WKB binary data with GeoPackage header
        """
        # GeoPackage header
        header = struct.pack('<2B', 0x47, 0x50)  # 'GP' magic
        header += struct.pack('<B', 0)  # version
        header += struct.pack('<B', 0x03)  # flags (little endian, no envelope)
        header += struct.pack('<I', self.srid)
        
        # WKB point
        wkb = struct.pack('<B', 1)  # Little endian
        wkb += struct.pack('<I', 1)  # Type: Point
        wkb += struct.pack('<2d', x, y)
        
        return header + wkb
    
    def encode_linestring(self, points: np.ndarray, 
                         validate: bool = True) -> bytes:
        """Encode a linestring as WKB with GeoPackage header.
        
        Args:
            points: Nx2 array of (x, y) coordinates in UTM
            validate: Whether to validate and clean geometry
            
        Returns:
            WKB binary data with GeoPackage header
        """
        if validate:
            points = self._validate_linestring_points(points)
        
        # Create shapely LineString
        line = LineString(points)
        std_wkb = shapely_wkb.dumps(line, output_dimension=2)
        
        return self._add_geopackage_header(std_wkb)
    
    def encode_polygon(self, points: np.ndarray,
                      validate: bool = True) -> bytes:
        """Encode a polygon as WKB with GeoPackage header.
        
        Args:
            points: Nx2 array of (x, y) coordinates in UTM
            validate: Whether to validate and clean geometry
            
        Returns:
            WKB binary data with GeoPackage header
        """
        if validate:
            points = self._validate_polygon_points(points)
        
        # Create shapely Polygon
        polygon = Polygon(points)
        std_wkb = shapely_wkb.dumps(polygon, output_dimension=2)
        
        return self._add_geopackage_header(std_wkb)
    
    def _add_geopackage_header(self, std_wkb: bytes) -> bytes:
        """Add GeoPackage header to standard WKB.
        
        Args:
            std_wkb: Standard WKB binary data
            
        Returns:
            WKB with GeoPackage header prepended
        """
        header = struct.pack('<2B', 0x47, 0x50)  # 'GP' magic
        header += struct.pack('<B', 0)  # version
        header += struct.pack('<B', 0x01)  # flags: binary, no envelope, little-endian
        header += struct.pack('<I', self.srid)
        
        return header + std_wkb
    
    def _validate_linestring_points(self, points: np.ndarray) -> np.ndarray:
        """Validate and clean linestring points.
        
        Args:
            points: Nx2 array of coordinates
            
        Returns:
            Cleaned array with at least 2 points, duplicates removed
        """
        if len(points) < 2:
            # Create dummy linestring
            return np.array([[0, 0], [1.0, 0]])
        
        # Remove duplicate consecutive points
        if len(points) >= 2:
            diffs = np.diff(points, axis=0)
            distances = np.sqrt((diffs ** 2).sum(axis=1))
            keep_mask = np.concatenate([[True], distances > 0.1])
            points = points[keep_mask]
            
            if len(points) < 2:
                return np.array([[0, 0], [1.0, 0]])
        
        return points
    
    def _validate_polygon_points(self, points: np.ndarray) -> np.ndarray:
        """Validate and clean polygon points.
        
        Args:
            points: Nx2 array of coordinates
            
        Returns:
            Cleaned array with at least 3 points
        """
        if len(points) < 3:
            # Create dummy polygon
            return np.array([[0, 0], [1, 0], [0.5, 1], [0, 0]])
        
        return points


class EpisodeMapWKBEncoder:
    """WKB encoder specialized for EpisodeMap data.
    
    Handles conversion from EpisodeMap's Nx4 format [x, y, z, valid]
    to UTM coordinates with proper offset application.
    """
    
    def __init__(self, transformer, origin_offset: Tuple[float, float] = (0.0, 0.0)):
        """Initialize episode map encoder.
        
        Args:
            transformer: CoordinateTransformer instance
            origin_offset: (x, y) offset to subtract from coordinates
        """
        self.transformer = transformer
        self.origin_offset = origin_offset
        self.encoder = GeoPackageWKBEncoder(srid=transformer.utm_zone_epsg)
    
    def encode_linestring_from_episode_map(self, points: np.ndarray) -> bytes:
        """Encode linestring from EpisodeMap format.
        
        Args:
            points: Nx4 array [x_meters, y_meters, z, valid]
            
        Returns:
            WKB binary data
        """
        # Filter valid points and extract x, y
        valid_mask = points[:, 3] > 0.5
        valid_points_local = points[valid_mask, :2].copy()
        
        # Apply origin offset
        valid_points_local[:, 0] -= self.origin_offset[0]
        valid_points_local[:, 1] -= self.origin_offset[1]
        
        # Convert to UTM
        utm_points = []
        for x_meters, y_meters in valid_points_local:
            utm_x, utm_y = self.transformer.local_to_utm(x_meters, y_meters)
            utm_points.append([utm_x, utm_y])
        
        utm_points = np.array(utm_points)
        
        return self.encoder.encode_linestring(utm_points)
    
    def encode_polygon_from_episode_map(self, points: np.ndarray) -> bytes:
        """Encode polygon from EpisodeMap format.
        
        Args:
            points: Nx4 array [x_meters, y_meters, z, valid]
            
        Returns:
            WKB binary data
        """
        # Filter valid points and extract x, y
        valid_mask = points[:, 3] > 0.5
        valid_points_local = points[valid_mask, :2].copy()
        
        # Apply origin offset
        valid_points_local[:, 0] -= self.origin_offset[0]
        valid_points_local[:, 1] -= self.origin_offset[1]
        
        # Convert to UTM
        utm_points = []
        for x_meters, y_meters in valid_points_local:
            utm_x, utm_y = self.transformer.local_to_utm(x_meters, y_meters)
            utm_points.append([utm_x, utm_y])
        
        utm_points = np.array(utm_points)
        
        return self.encoder.encode_polygon(utm_points)
    
    def encode_linestring_utm_direct(self, points: np.ndarray,
                                     utm_origin_x: float = None,
                                     utm_origin_y: float = None) -> bytes:
        """Encode linestring with direct UTM coordinate specification.
        
        Used for traffic lights and lane connectors that need precise UTM control.
        
        Args:
            points: Either Nx4 [x, y, z, valid] or Nx3 [x, y, z] in local coords
            utm_origin_x: UTM X origin to add (if None, points assumed already in UTM)
            utm_origin_y: UTM Y origin to add (if None, points assumed already in UTM)
            
        Returns:
            WKB binary data
        """
        # Handle both Nx3 and Nx4 formats
        if points.shape[1] == 4:
            valid_mask = points[:, 3] > 0.5
            local_points = points[valid_mask, :2]
        else:
            local_points = points[:, :2]
        
        # Convert to UTM if origin provided
        if utm_origin_x is not None and utm_origin_y is not None:
            utm_points = np.column_stack([
                local_points[:, 0] + utm_origin_x,
                local_points[:, 1] + utm_origin_y
            ])
        else:
            utm_points = local_points
        
        return self.encoder.encode_linestring(utm_points)
    
    def encode_polygon_utm_direct(self, points: np.ndarray) -> bytes:
        """Encode polygon assuming points are already in UTM.
        
        Args:
            points: Nx4 array [x_utm, y_utm, z, valid]
            
        Returns:
            WKB binary data
        """
        valid_mask = points[:, 3] > 0.5
        valid_points = points[valid_mask, :2]
        
        return self.encoder.encode_polygon(valid_points)
