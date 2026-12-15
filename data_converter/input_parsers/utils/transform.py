# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from __future__ import annotations
import copy

import numpy as np
from bevad_sim.data_interface.odometry import Odometry
from bevad_sim.data_interface.world_state import WorldStateUtils, WorldState
from bevad_sim.data_interface.data_types import DynamicAgentType
from bevad_sim.data_interface.core_container import CoreContainer


def get_bounding_box_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Get the 4 corners of an oriented bounding box in world coordinates.
    
    Args:
        x, y: Center position
        yaw: Orientation angle in radians
        length: Length of bounding box (along x-axis in local frame)
        width: Width of bounding box (along y-axis in local frame)
    
    Returns:
        Array of shape (4, 2) containing the 4 corner points
    """
    # Half dimensions
    half_length = length / 2
    half_width = width / 2
    
    # Local corners (centered at origin)
    local_corners = np.array([
        [half_length, half_width],    # Front-right
        [half_length, -half_width],   # Front-left
        [-half_length, -half_width],  # Rear-left
        [-half_length, half_width]    # Rear-right
    ])
    
    # Rotation matrix
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    rotation_matrix = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw, cos_yaw]
    ])
    
    # Transform to world coordinates
    world_corners = (rotation_matrix @ local_corners.T).T + np.array([x, y])
    return world_corners


def separating_axis_test(corners1: np.ndarray, corners2: np.ndarray) -> bool:
    """Check if two oriented bounding boxes overlap using Separating Axis Theorem.
    
    Args:
        corners1: Shape (4, 2) - corners of first box
        corners2: Shape (4, 2) - corners of second box
    
    Returns:
        True if boxes overlap (collision), False otherwise
    """
    # Get axes to test (perpendicular to edges of both boxes)
    axes = []
    
    # Axes from box 1
    for i in range(4):
        edge = corners1[(i + 1) % 4] - corners1[i]
        # Perpendicular axis (2D: swap and negate one component)
        axis = np.array([-edge[1], edge[0]])
        axis_norm = np.linalg.norm(axis)
        if axis_norm > 1e-6:
            axes.append(axis / axis_norm)
    
    # Axes from box 2
    for i in range(4):
        edge = corners2[(i + 1) % 4] - corners2[i]
        axis = np.array([-edge[1], edge[0]])
        axis_norm = np.linalg.norm(axis)
        if axis_norm > 1e-6:
            axes.append(axis / axis_norm)
    
    # Test each axis
    for axis in axes:
        # Project all corners onto axis
        proj1 = corners1 @ axis
        proj2 = corners2 @ axis
        
        # Get min and max projections
        min1, max1 = proj1.min(), proj1.max()
        min2, max2 = proj2.min(), proj2.max()
        
        # Check for separation
        if max1 < min2 or max2 < min1:
            return False  # Separated on this axis - no collision
    
    return True  # No separating axis found - collision!


def has_collision(world_state: WorldState, ego_idx: int) -> bool:
    """Check if ego candidate has any collision with other agents in any frame.
    
    Args:
        world_state: WorldState object
        ego_idx: Index of the ego candidate agent
    
    Returns:
        True if collision detected in any frame, False otherwise
    """
    num_agents = world_state.track_id.shape[2]
    num_frames = world_state.track_id.shape[1]
    
    # Check each frame
    for t in range(num_frames):
        # Get ego bounding box
        ego_transform = world_state.transform[0, t, ego_idx]
        ego_x, ego_y = ego_transform[0, 3], ego_transform[1, 3]
        ego_yaw = np.arctan2(ego_transform[1, 0], ego_transform[0, 0])
        ego_extent = world_state.extent[0, t, ego_idx]
        ego_length, ego_width = ego_extent[0], ego_extent[1]
        
        # Get ego corners
        ego_corners = get_bounding_box_corners(ego_x, ego_y, ego_yaw, ego_length, ego_width)
        
        # Check against all other agents
        for j in range(num_agents):
            if j == ego_idx:
                continue
            
            # Skip invalid agents
            if world_state.is_valid[0, t, j] < 0.5:
                continue
            
            # Get other agent bounding box
            other_transform = world_state.transform[0, t, j]
            other_x, other_y = other_transform[0, 3], other_transform[1, 3]
            other_yaw = np.arctan2(other_transform[1, 0], other_transform[0, 0])
            other_extent = world_state.extent[0, t, j]
            other_length, other_width = other_extent[0], other_extent[1]
            
            # Get other agent corners
            other_corners = get_bounding_box_corners(other_x, other_y, other_yaw, other_length, other_width)
            
            # Check for collision
            if separating_axis_test(ego_corners, other_corners):
                return True  # Collision detected
    
    return False  # No collisions


def auto_select_ego(world_state: WorldState, min_vel: float = 3.0) -> list[int]:
    """Selects agents that qualify as ego candidates.

    Args:
        episode: A single-batch CoreContainer episode.
        min_vel: Minimum velocity threshold for both max and initial velocity.

    Returns:
        Track IDs of selected ego candidates.
    """

    assert world_state.shape[0] == 1
    res_agents = []

    if world_state is None:
        raise AttributeError("world_state is None")
    num_agents = world_state.track_id.shape[2]
    for i in range(num_agents):
        if world_state.category[0, 0, i] != DynamicAgentType.VEHICLE:
            continue
        # if np.min(episode.world_state.is_valid[0, :, i]) < 1.0:
        #     continue
        
        # Check maximum velocity across the entire sequence
        if np.max(world_state.dynamics[0, :, i, 0]) < min_vel:
            continue
        
        # NEW: Check initial velocity (first frame) to avoid starting from rest
        # This prevents planner from getting stuck with zero initial velocity
        initial_velocity = world_state.dynamics[0, 0, i, 0]
        if initial_velocity < min_vel * 0.5:  # Allow slightly lower initial velocity (50% of min_vel)
            continue
        
        # Check that is_valid never contains a 0 (all values must be 1)
        if np.any(world_state.is_valid[0, :, i] == 0):
            continue
        if np.any(world_state.is_valid[0, world_state.track_id[0, :, :] == world_state.track_id[0, 0, i]] == 0):
            continue
        
        # Check for collisions with other agents
        if has_collision(world_state, i):
            continue
        
        res_agents.append(world_state.track_id[0, 0, i])

    # Remove elements that appear more than once
    unique_agents = []
    agent_counts = {}
    
    # Count occurrences
    for agent in res_agents:
        agent_counts[agent] = agent_counts.get(agent, 0) + 1
    
    # Keep only agents that appear exactly once
    for agent in res_agents:
        if agent_counts[agent] == 1 and agent not in unique_agents:
            unique_agents.append(agent)   
    return unique_agents

class SelectEgo:
    """
    A transform that selects a suitable ego vehiclöe from world state.
    Helpful for data without specified ego like drone data.
    """

    def __init__(self, min_vel: float = 3.0):
        super().__init__()
        self.min_vel = min_vel

    def __call__(self, container: CoreContainer) -> CoreContainer:
        assert container.shape[0] == 1
        if container.world_state is None:
            raise AttributeError("container.world_state is None")
        
        res_agents = auto_select_ego(container.world_state, self.min_vel)
        new_ccs = []
        for ego_candidate in res_agents:
            new_cc = copy.deepcopy(container)
            new_cc.world_state.ego_id = np.array([ego_candidate])
            new_ccs.append(new_cc)
        return new_ccs
    


class InitOdometry:
    def __call__(self, container: CoreContainer) -> CoreContainer:
        """
        Initialize odometry if not present in the container.
        Computes 3D velocity and acceleration from transform differentiation.
        """
        if container.odometry is None:
            if container.world_state is None:
                raise ValueError("Cannot initialize odometry without world state.")
            ws = container.world_state
            ego_idx = WorldStateUtils.get_idx_by_id(ws, ws.ego_id)

            odom = Odometry.create_empty()

            # Extract ego transform: (1, T, 4, 4)
            odom.transform = ws.transform[:, :, ego_idx, :, :].copy()

            # Get dt from frame rate
            dt = 1.0 / container.episode_meta.frame_rate[0]

            # Extract positions from transform: (1, T, 3)
            positions = odom.transform[:, :, :3, 3].copy()

            # Compute velocity by differentiating position: (1, T, 3)
            # Use forward difference, pad last frame with same value
            vel_diff_global = np.diff(positions, axis=1) / dt
            vel_diff_global = np.concatenate([vel_diff_global, vel_diff_global[:, -1:, :]], axis=1)
            
            # Transform velocities from global frame to ego's local frame
            # NuPlan convention: velocities are in body frame (forward=x, left=y, up=z)
            odom.velocity = np.zeros_like(vel_diff_global)
            for t in range(odom.transform.shape[1]):
                R = odom.transform[0, t, :3, :3]  # Rotation matrix: local -> global
                R_inv = R.T  # Inverse rotation: global -> local
                odom.velocity[0, t, :] = R_inv @ vel_diff_global[0, t, :]

            # Compute acceleration by differentiating velocity in local frame: (1, T, 3)
            acc_diff = np.diff(odom.velocity, axis=1) / dt
            odom.acceleration = np.concatenate([acc_diff, acc_diff[:, -1:, :]], axis=1)
            # Acceleration is also in local frame (already computed from local velocities)

            # Angular velocity: extract yaw rate from rotation matrices
            # For now, use scalar from dynamics and set x,y to 0
            ang_vel_z = ws.dynamics[:, :, ego_idx, 2:3].copy()  # (1, T, 1)
            odom.angular_velocity = np.concatenate([
                np.zeros_like(ang_vel_z),  # x
                np.zeros_like(ang_vel_z),  # y
                ang_vel_z                   # z
            ], axis=-1)  # (1, T, 3)

            # Speed as velocity norm
            odom.speed = np.linalg.norm(odom.velocity, axis=-1, keepdims=True)  # (1, T, 1)
            container.odometry = odom

        return container
    
