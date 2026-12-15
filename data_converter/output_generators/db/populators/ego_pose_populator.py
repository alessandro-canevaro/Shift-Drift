# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Ego pose table populator."""

import numpy as np
from typing import Tuple


class EgoPosePopulator:
    """Populates ego_pose table from CoreContainer odometry/world_state."""
    
    def __init__(self, conn, transformer, tokens, coordinate_offset):
        """Initialize populator.
        
        Args:
            conn: Database connection
            transformer: CoordinateTransformer instance
            tokens: TokenManager instance
            coordinate_offset: (x, y) coordinate offset
        """
        self.conn = conn
        self.transformer = transformer
        self.tokens = tokens
        self.coordinate_offset = coordinate_offset
        self.num_frames = 0
    
    def populate(self, core):
        """Populate ego_pose table from CoreContainer.
        
        Args:
            core: CoreContainer with odometry or world_state data
        """
        cursor = self.conn.cursor()
        
        # Get ego data from odometry or world_state
        ws = core.world_state
        odom = core.odometry
        
        if odom is not None and odom.transform is not None:
            transforms = odom.transform
            velocities = odom.velocity if odom.velocity is not None else None
            accelerations = odom.acceleration if odom.acceleration is not None else None
            angular_rates = odom.angular_velocity if odom.angular_velocity is not None else None
        elif ws is not None and ws.transform is not None:
            transforms = ws.transform
            velocities = ws.dynamics[:, :, :3] if ws.dynamics is not None else None
            accelerations = ws.dynamics[:, :, 3:6] if ws.dynamics is not None else None
            angular_rates = ws.dynamics[:, :, 6:9] if ws.dynamics is not None else None
        else:
            raise ValueError("CoreContainer has no odometry or world_state data")
        
        self.num_frames = transforms.shape[1]
        
        # Get timestamps at 20Hz
        timestamps_relative = np.arange(self.num_frames) * 0.05
        
        # Get base timestamp from log
        cursor.execute("SELECT timestamp FROM log WHERE token = ?", (self.tokens.log_token,))
        result = cursor.fetchone()
        base_timestamp_s = result[0] / 1_000_000 if result else 1704067200
        
        for t in range(self.num_frames):
            # Extract pose
            transform = transforms[0, t]
            x, y, z = transform[0, 3], transform[1, 3], transform[2, 3]
            
            # Apply coordinate offset
            x -= self.coordinate_offset[0]
            y -= self.coordinate_offset[1]
            
            # Convert rotation matrix to quaternion
            R = transform[:3, :3]
            qw, qx, qy, qz = self._rotation_matrix_to_quaternion(R)
            
            # Extract velocities and accelerations
            vx = vy = vz = 0.0
            ax = ay = az = 0.0
            arx = ary = arz = 0.0
            
            if velocities is not None:
                vx, vy, vz = float(velocities[0, t, 0]), float(velocities[0, t, 1]), float(velocities[0, t, 2])
            if accelerations is not None:
                ax, ay, az = float(accelerations[0, t, 0]), float(accelerations[0, t, 1]), float(accelerations[0, t, 2])
            if angular_rates is not None:
                arx, ary, arz = float(angular_rates[0, t, 0]), float(angular_rates[0, t, 1]), float(angular_rates[0, t, 2])
            
            # Create timestamp
            timestamp_us = int((base_timestamp_s + timestamps_relative[t]) * 1_000_000)
            
            # Convert to UTM
            utm_x, utm_y = self.transformer.local_to_utm(x, y)
            epsg = self.transformer.utm_zone_epsg
            
            # Create and store token
            token = self.tokens.add_ego_pose_token()
            
            cursor.execute("""
                INSERT INTO ego_pose (
                    token, timestamp, x, y, z, qw, qx, qy, qz,
                    vx, vy, vz, acceleration_x, acceleration_y, acceleration_z,
                    angular_rate_x, angular_rate_y, angular_rate_z, epsg, log_token
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                token, timestamp_us, utm_x, utm_y, z, qw, qx, qy, qz,
                vx, vy, vz, ax, ay, az, arx, ary, arz, epsg, self.tokens.log_token
            ))
        
        self.conn.commit()
    
    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> Tuple[float, float, float, float]:
        """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
        trace = np.trace(R)
        
        if trace > 0:
            s = 2.0 * np.sqrt(trace + 1.0)
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        
        return qw, qx, qy, qz
