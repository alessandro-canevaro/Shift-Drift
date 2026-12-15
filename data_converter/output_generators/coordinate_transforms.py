# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Coordinate transformation utilities for Core2NuPlan conversion.

This module provides unified coordinate transformation between different systems:
- Local Cartesian (meters) 
- GPS (latitude/longitude degrees)
- UTM (Universal Transverse Mercator, meters)
"""

from typing import Tuple
import numpy as np
from pyproj import Transformer


class CoordinateTransformer:
    """Handles coordinate transformations between local, GPS, and UTM systems.
    
    Attributes:
        gps_origin: (latitude, longitude) in degrees
        utm_origin: (utm_x, utm_y) in meters
        utm_zone_epsg: EPSG code for UTM zone (default: 32648 for UTM Zone 48N)
    """
    
    # Standard EPSG codes
    EPSG_WGS84 = 4326
    EPSG_UTM_48N = 32648
    
    def __init__(self, gps_origin: Tuple[float, float] = (0.0, 105.0), 
                 utm_zone_epsg: int = EPSG_UTM_48N):
        """Initialize coordinate transformer.
        
        Args:
            gps_origin: (latitude, longitude) GPS origin for conversions.
                       Default is UTM Zone 48N center (0.0°N, 105.0°E).
                       Works for any region since egocentric transforms preserve
                       relative geometry regardless of absolute position.
            utm_zone_epsg: EPSG code for UTM zone (default: 32648 = UTM 48N)
        """
        self.gps_origin = gps_origin
        self.utm_zone_epsg = utm_zone_epsg
        
        # Create transformer from WGS84 lat/lon to UTM
        self._transformer = Transformer.from_crs(
            f"EPSG:{self.EPSG_WGS84}", 
            f"EPSG:{utm_zone_epsg}", 
            always_xy=True
        )
        
        # Calculate UTM origin from GPS origin
        origin_lon, origin_lat = gps_origin[1], gps_origin[0]  # (lon, lat) for pyproj
        self.utm_origin_x, self.utm_origin_y = self._transformer.transform(
            origin_lon, origin_lat
        )
        
        # Calculate conversion factors for meters <-> degrees at this latitude
        self.meters_per_deg_lat = 111320.0  # approximately constant
        self.meters_per_deg_lon = 111320.0 * np.cos(np.radians(gps_origin[0]))
    
    def local_to_utm(self, x: float, y: float) -> Tuple[float, float]:
        """Convert local Cartesian coordinates (meters) to UTM.
        
        Args:
            x, y: Local coordinates in meters relative to local origin
            
        Returns:
            (utm_x, utm_y) in meters
        """
        utm_x = self.utm_origin_x + x
        utm_y = self.utm_origin_y + y
        return utm_x, utm_y
    
    def local_to_gps(self, x: float, y: float) -> Tuple[float, float]:
        """Convert local Cartesian coordinates (meters) to GPS (lat, lon).
        
        Args:
            x, y: Local coordinates in meters
            
        Returns:
            (latitude, longitude) in degrees
        """
        lat = self.gps_origin[0] + (y / self.meters_per_deg_lat)
        lon = self.gps_origin[1] + (x / self.meters_per_deg_lon)
        return lat, lon
    
    def apply_offset(self, points: np.ndarray, offset: Tuple[float, float]) -> np.ndarray:
        """Apply coordinate offset to point array.
        
        Args:
            points: Nx2 array of (x, y) coordinates
            offset: (x_offset, y_offset) to subtract from coordinates
            
        Returns:
            Offset points array
        """
        offset_points = points.copy()
        offset_points[:, 0] -= offset[0]
        offset_points[:, 1] -= offset[1]
        return offset_points
