# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Temporal interpolation for CoreContainer data.

Provides utilities to upsample CoreContainer data from lower to higher
temporal frequencies (e.g., 10Hz to 20Hz).
"""

import copy
import logging
import numpy as np
from bevad_sim.data_interface.core_container import CoreContainer

logger = logging.getLogger(__name__)


class TemporalInterpolator:
    """Interpolates CoreContainer data to higher temporal resolution."""
    
    @staticmethod
    def interpolate_to_frequency(core: CoreContainer, 
                                 target_frequency_hz: float = 20,
                                 source_frequency_hz: float = 10) -> CoreContainer:
        """Interpolate CoreContainer to target frequency.
        
        Args:
            core: Input CoreContainer
            target_frequency_hz: Target frequency in Hz (default: 20)
            source_frequency_hz: Source frequency in Hz (default: 10)
            
        Returns:
            New CoreContainer at target frequency
        """
        ratio = target_frequency_hz / source_frequency_hz
        
        if abs(ratio - 1.0) < 0.01:
            # No interpolation needed
            return core
        
        logger.debug(f"Interpolating CoreContainer from {source_frequency_hz}Hz to {target_frequency_hz}Hz (ratio: {ratio:.2f})...")
        
        interpolated_core = copy.deepcopy(core)
        
        # Interpolate odometry
        if interpolated_core.odometry is not None:
            interpolated_core.odometry = TemporalInterpolator._interpolate_odometry(
                interpolated_core.odometry, ratio, source_frequency_hz, target_frequency_hz
            )
        
        # Interpolate world_state
        if interpolated_core.world_state is not None:
            interpolated_core.world_state = TemporalInterpolator._interpolate_world_state(
                interpolated_core.world_state, ratio, source_frequency_hz, target_frequency_hz
            )
                
        # Update step_meta timestamps
        if interpolated_core.step_meta is not None and interpolated_core.step_meta.timestamps is not None:
            interpolated_core.step_meta.timestamps = TemporalInterpolator._interpolate_array(
                interpolated_core.step_meta.timestamps, ratio
            )
        
        # Update episode_meta frame_rate to reflect new frequency
        if interpolated_core.episode_meta is not None:
            interpolated_core.episode_meta.frame_rate = np.array([target_frequency_hz])
        
        logger.debug(f"Interpolation complete: {interpolated_core.shape[1]} frames at {target_frequency_hz}Hz")
        
        return interpolated_core
    
    @staticmethod
    def _interpolate_array(data: np.ndarray, ratio: float) -> np.ndarray:
        """Interpolate numpy array along time dimension (axis=1) using linear interpolation.
        
        Args:
            data: Input array with time along axis 1
            ratio: Frequency ratio (target_hz / source_hz)
            
        Returns:
            Interpolated array
        """
        if data is None:
            return None
        
        T = data.shape[1]
        # Calculate new number of time steps
        # For 188 frames at 12.5Hz -> 20Hz: 188 * (20/12.5) = 300.8 -> 301 frames
        new_T = int(np.round(T * ratio))
        
        new_shape = list(data.shape)
        new_shape[1] = new_T
        new_data = np.zeros(new_shape, dtype=data.dtype)
        
        # Create interpolation indices
        old_indices = np.arange(T)
        new_indices = np.linspace(0, T - 1, new_T)
        
        # Handle different array shapes
        if len(data.shape) == 2:
            # Shape: (batch, time) or (time, features)
            for i in range(data.shape[0]):
                new_data[i, :] = np.interp(new_indices, old_indices, data[i, :])
        elif len(data.shape) == 3:
            # Shape: (batch, time, features)
            for i in range(data.shape[0]):
                for j in range(data.shape[2]):
                    new_data[i, :, j] = np.interp(new_indices, old_indices, data[i, :, j])
        elif len(data.shape) == 4:
            # Shape: (batch, time, agents, features) or (batch, time, 4, 4) for transforms
            for i in range(data.shape[0]):
                for j in range(data.shape[2]):
                    for k in range(data.shape[3]):
                        new_data[i, :, j, k] = np.interp(new_indices, old_indices, data[i, :, j, k])
        elif len(data.shape) == 5:
            # Shape: (batch, time, agents, 4, 4) for per-agent transforms
            for i in range(data.shape[0]):
                for j in range(data.shape[2]):
                    for k in range(data.shape[3]):
                        for m in range(data.shape[4]):
                            new_data[i, :, j, k, m] = np.interp(new_indices, old_indices, data[i, :, j, k, m])
        else:
            raise ValueError(f"Unsupported array shape: {data.shape}")
        
        return new_data
    
    @staticmethod
    def _interpolate_nearest(data: np.ndarray, ratio: float) -> np.ndarray:
        """Interpolate using nearest neighbor (for discrete data like IDs).
        
        Args:
            data: Input array
            ratio: Frequency ratio (target_hz / source_hz)
            
        Returns:
            Interpolated array with nearest neighbor values
        """
        if data is None:
            return None
        
        T = data.shape[1]
        new_T = int(np.round(T * ratio))
        
        new_shape = list(data.shape)
        new_shape[1] = new_T
        new_data = np.zeros(new_shape, dtype=data.dtype)
        
        # Create indices for nearest neighbor
        old_indices = np.arange(T)
        new_indices = np.linspace(0, T - 1, new_T)
        nearest_indices = np.round(new_indices).astype(int)
        nearest_indices = np.clip(nearest_indices, 0, T - 1)
        
        # Copy nearest values
        new_data[:, :] = data[:, nearest_indices]
        
        return new_data
    
    @staticmethod
    def _interpolate_odometry(odometry, ratio: float, source_hz: float, target_hz: float):
        """Interpolate odometry data."""
        if odometry.transform is not None:
            odometry.transform = TemporalInterpolator._interpolate_array(odometry.transform, ratio)
        if odometry.velocity is not None:
            odometry.velocity = TemporalInterpolator._interpolate_array(odometry.velocity, ratio)
        if odometry.acceleration is not None:
            odometry.acceleration = TemporalInterpolator._interpolate_array(odometry.acceleration, ratio)
        if odometry.angular_velocity is not None:
            odometry.angular_velocity = TemporalInterpolator._interpolate_array(odometry.angular_velocity, ratio)
        return odometry
    
    @staticmethod
    def _interpolate_world_state(world_state, ratio: float, source_hz: float, target_hz: float):
        """Interpolate world state data.
        
        CRITICAL FIX: When interpolating, we must ensure that invalid agents don't
        contribute to the interpolation. The issue is that invalid agents still have
        transform data in the array (stale/garbage), and linear interpolation will
        blend valid and invalid agent data, creating teleportation artifacts.
        
        Solution: Interpolate is_valid FIRST, then only interpolate transform/dynamics
        for agents that are valid in BOTH adjacent source frames.
        """
        T = world_state.transform.shape[1] if world_state.transform is not None else 0
        new_T = int(np.round(T * ratio))
        
        # Save original data before interpolation
        orig_is_valid = world_state.is_valid.copy() if world_state.is_valid is not None else None
        orig_transform = world_state.transform.copy() if world_state.transform is not None else None
        
        # Interpolate discrete data FIRST (track_id, category) using nearest neighbor
        if world_state.track_id is not None:
            world_state.track_id = TemporalInterpolator._interpolate_nearest(world_state.track_id, ratio)
        if world_state.category is not None:
            world_state.category = TemporalInterpolator._interpolate_nearest(world_state.category, ratio)
        
        # Interpolate is_valid
        if world_state.is_valid is not None:
            world_state.is_valid = TemporalInterpolator._interpolate_array(
                world_state.is_valid.astype(float), ratio
            ) > 0.5
        
        # Now interpolate continuous data, but ONLY for agents that are valid in source frames
        # Create a mask for safe interpolation
        old_indices = np.arange(T)
        new_indices = np.linspace(0, T - 1, new_T)
        
        # For each interpolated frame, check if it's safe to use the interpolated data
        for agent_idx in range(orig_transform.shape[2]):
            for t_new in range(new_T):
                t_old = new_indices[t_new]
                t_floor = int(np.floor(t_old))
                t_ceil = int(np.ceil(t_old))
                
                # If this is an exact source frame (not interpolated), use it as-is
                if t_floor == t_ceil:
                    continue
                
                # Check if agent is valid in BOTH adjacent source frames
                valid_floor = orig_is_valid[0, t_floor, agent_idx] > 0.5
                valid_ceil = orig_is_valid[0, t_ceil, agent_idx] > 0.5
                
                # If agent is NOT valid in both frames, mark as invalid
                # (don't trust interpolated transform data)
                if not (valid_floor and valid_ceil):
                    world_state.is_valid[0, t_new, agent_idx] = False
        
        # Now do the standard interpolation for continuous data
        if world_state.transform is not None:
            world_state.transform = TemporalInterpolator._interpolate_array(world_state.transform, ratio)
        if world_state.dynamics is not None:
            world_state.dynamics = TemporalInterpolator._interpolate_array(world_state.dynamics, ratio)
        if world_state.extent is not None:
            world_state.extent = TemporalInterpolator._interpolate_array(world_state.extent, ratio)
        
        
        return world_state
    

