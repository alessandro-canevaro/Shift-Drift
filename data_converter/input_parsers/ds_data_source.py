# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

import os
import json
import logging
import hashlib
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
from bevad_sim.data_interface.episode_meta import EpisodeMeta
from bevad_sim.data_interface.core_container import CoreContainer
from bevad_sim.data_interface.world_state import WorldState, TransformsOperations
from bevad_sim.data_interface.step_meta import StepMeta
from bevad_sim.data_interface.episode_map import (
    EpisodeMapUtils,
    MapContainer,
    EpisodeMap,
)
from bevad_sim.data_interface.data_types import DynamicAgentType
import data_converter.input_parsers.utils.open_drive_to_epmap_reader as odr
from data_converter.config.constants import ConversionConstants

logger = logging.getLogger(__name__)
    
class DSEpisodeAccessor:
    def __init__(
        self,
        ann_df: pd.DataFrame,
        frame_df: pd.DataFrame,
        start_idx: int,
        ep_length: int,
        episode_meta: EpisodeMeta,
        emap: MapContainer,
    ) -> None:
        self.ann_df = ann_df
        self.frame_df = frame_df

        self.start_idx = start_idx
        self.cur_idx = start_idx
        self.end_idx = start_idx + ep_length
        self.frame_ids = frame_df["frame_id"].unique()
        self.start_time = self.frame_df["time"][0].value / 1e6  # datetime64[us] to seconds
        self.type_dict = self.get_type_dict()
        self.columns = ann_df.columns
        self.emap = emap
        self.episode_meta = episode_meta
        self._prev_world_state: Optional[WorldState] = None

    def get_type_dict(self) -> Dict[str, DynamicAgentType]:
        type_dict = {}
        type_dict["car"] = DynamicAgentType.VEHICLE
        type_dict["person"] = DynamicAgentType.PEDESTRIAN
        type_dict["bicycle"] = DynamicAgentType.CYCLIST
        type_dict["trailer"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["motorcycle"] = DynamicAgentType.MOTORCYCLIST
        type_dict["truck"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["bus"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["scooter"] = DynamicAgentType.MOTORCYCLIST
        type_dict["train"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["animal"] = DynamicAgentType.UNKNOWN
        type_dict["bicycle_rack"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["movable_object"] = DynamicAgentType.UNKNOWN
        type_dict["agricultural_vehicle"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["construction_vehicle"] = DynamicAgentType.LARGE_VEHICLE
        type_dict["pickup"] = DynamicAgentType.VEHICLE
        type_dict["van"] = DynamicAgentType.VEHICLE
        return type_dict

    def entry_from_np_array(self, agents_np: np.ndarray, entry_name: str) -> np.ndarray:
        return np.expand_dims(
            agents_np[:, self.columns.get_loc(entry_name)].astype(np.float64),
            axis=(0, 1),
        )

    def entries_from_np_array(self, agents_np: np.ndarray, entry_name_from: str, entry_name_to: str) -> np.ndarray:
        return np.expand_dims(
            agents_np[
                :,
                self.columns.get_loc(entry_name_from) : self.columns.get_loc(
                    entry_name_to
                )
                + 1,
            ].astype(np.float64),
            axis=(0, 1),
        )

    def agents_to_world_state(self, agent_entries: pd.DataFrame, prev_world_state: Optional[WorldState] = None) -> WorldState:
        """Convert agent entries to world state.
        
        Args:
            agent_entries: DataFrame with agent data
            prev_world_state: Previous timestep world state for yaw stabilization
        """
        agents_np = agent_entries.to_numpy()

        ws = WorldState._create_zeros(b=1, t=1, n=len(agents_np))

        ws.transform = TransformsOperations.get_transforms_from_xyz_rpy(
            self.entry_from_np_array(agents_np, "translation_x"),
            self.entry_from_np_array(agents_np, "translation_y"),
            self.entry_from_np_array(agents_np, "translation_z"),
            self.entry_from_np_array(agents_np, "rotation_x"),
            self.entry_from_np_array(agents_np, "rotation_y"),
            self.entry_from_np_array(agents_np, "rotation_z"),
        )

        ws.extent = self.entries_from_np_array(agents_np, "dimension_x", "dimension_z")

        vel = np.linalg.norm(
            self.entries_from_np_array(agents_np, "velocity_x", "velocity_z"), axis=3
        )
        acc = np.linalg.norm(
            self.entries_from_np_array(agents_np, "acceleration_x", "acceleration_z"),
            axis=3,
        )
        ang_vel = self.entry_from_np_array(agents_np, "angular_velocity_z")

        ws.dynamics = np.stack([vel, acc, ang_vel, np.zeros_like(vel)], axis=-1)

        for agent_idx in range(len(agents_np)):
            ws.category[0, 0, agent_idx] = self.type_dict[
                agents_np[agent_idx, self.columns.get_loc("category")]
            ]

        ws.track_id = np.expand_dims(
            agents_np[:, self.columns.get_loc("track_id")].astype(np.int32), axis=(0, 1)
        )

        ws.is_valid = np.ones((1, 1, len(agents_np)), dtype=np.int8)
        
        if prev_world_state is not None:
            for agent_idx in range(len(agents_np)):
                current_vel = vel[0, 0, agent_idx]
                
                if current_vel < ConversionConstants.STATIC_OBJECT_THRESHOLD_MS:
                    current_track_id = ws.track_id[0, 0, agent_idx]
                    for prev_idx in range(prev_world_state.track_id.shape[2]):
                        if prev_world_state.track_id[0, 0, prev_idx] == current_track_id:
                            prev_transform = prev_world_state.transform[0, 0, prev_idx]
                            ws.transform[0, 0, agent_idx, :3, :3] = prev_transform[:3, :3]
                            break

        return ws

    def get_next(self) -> Optional[CoreContainer]:
        if self.cur_idx >= self.end_idx:
            return None

        cc = CoreContainer.create_empty()
        cc.is_valid = np.array([[True]])
        frame_id = self.frame_ids[self.cur_idx]
        agent_entries = self.ann_df[self.ann_df["frame_id"] == frame_id]

        ws = self.agents_to_world_state(agent_entries, self._prev_world_state)
        self._prev_world_state = ws

        cc.world_state = ws

        cc.episode_meta = self.episode_meta
        cc.map_container = self.emap

        timestamp = self.frame_df["time"][self.cur_idx].value / ConversionConstants.MICROSECONDS_PER_SECOND

        cc.step_meta = StepMeta(
            is_valid=np.array([1]).reshape(1, 1),
            frame_ids=np.array([frame_id]).reshape(1, 1),
            timestamps=np.array([timestamp - self.start_time]).reshape(1, 1),
            reward=np.array([0.0]).reshape(1, 1),
            terminated=np.array([0]).reshape(1, 1).astype(bool),
            truncated=np.array([0]).reshape(1, 1).astype(bool),
            info=[[{}]],
        )

        self.cur_idx += 1
        return cc


class DSDataSource:
    def get_samples(self, input_folder: str) -> List[Tuple[str, int]]:
        samples = []

        # Sorted, since the order of os.walk depends on the file system and the sample index is part of the file names
        tfolders = sorted(os.walk(input_folder))
        data_folders = []

        for f in tfolders:
            if "annotations.parquet" in f[2] and "frames.parquet" in f[2]:
                data_folder = "/".join(f[0].split("/")[:-2])
                if not os.path.isfile(data_folder + "/data_meta.json"):
                    logger.warning("Meta data not found: " + data_folder + "/data_meta.json")
                    continue
                root_folder = "/".join(f[0].split("/")[:-4])
                if not os.path.isfile(root_folder + "/map.xodr"):
                    logger.warning("Map XODR not found: " + root_folder + "/map.xodr")

                data_folders.append(f)

        logger.info("Found " + str(len(data_folders)) + " folders: ")
        for f in data_folders:
            logger.debug(f[0])
            frames_path = os.path.join(f[0], "frames.parquet")
            frames_df = pd.read_parquet(frames_path)
            num_frames = len(frames_df)
            frames_list = np.arange(
                stop=num_frames - self.episode_length, step=self.episode_delta
            )
            for i in frames_list:
                samples.append((f[0], i))

        logger.info("Containing: " + str(len(samples)) + " samples")

        return samples

    def __init__(self, input_folder: str, config: Dict) -> None:
        self.config = config
        self.episode_length = config["episode_length"]
        self.episode_delta = config["episode_delta"]
        self.loaded_file = ""
        self.ann_df = None
        self.frame_df = None
        self.emap = None
        self.samples = self.get_samples(input_folder)

    @classmethod
    def default_config(cls) -> Dict[str, int]:
        config = {
            "episode_length": 100,
            "episode_delta": 50,
        }

        return config

    def __len__(self) -> int:
        return len(self.samples)

    def get_episode_iterator(self, idx: int) -> 'DSEpisodeAccessor':
        file_path = self.samples[idx][0]
        frame_idx = self.samples[idx][1]

        if self.loaded_file != file_path:
            anns_path = os.path.join(file_path, "annotations.parquet")
            self.ann_df = pd.read_parquet(anns_path)
            frames_path = os.path.join(file_path, "frames.parquet")
            self.frame_df = pd.read_parquet(frames_path)

            data_root_folder = "/".join(file_path.split("/")[:-4])
            map_file = os.path.join(data_root_folder, "map.xodr")
            if os.path.isfile(map_file):
                tmap = odr.load_from_file(str(map_file))

                EpisodeMapUtils.generate_connectivity(tmap)
                self.emap = MapContainer(is_valid=np.array([True]), maps=[tmap])
            else:
                self.emap = MapContainer(is_valid=np.array([False]), maps=[EpisodeMap.create_empty()])

        self.loaded_file = file_path
        file_id_full = os.path.split(file_path)[-1]
        
        parts = file_path.split("/")
        if "release" in parts:
            release_idx = parts.index("release")
            location = parts[release_idx - 1]
        else:
            location = parts[-6] if len(parts) > 6 else "unknown"
        
        hash_hex = hashlib.md5(file_id_full.encode()).hexdigest()[:6]
        
        # Include starting frame and ego index in episode_id: hash_startframe_egoidx
        file_id = f"{hash_hex}_{frame_idx}_{idx:03d}"

        meta_data = load_json("/".join(file_path.split("/")[:-2]) + "/data_meta.json")
        meta_data["start_frame"] = idx * 2

        time_diffs = np.diff(self.frame_df["time"].to_numpy().astype(np.int64))
        frame_rate = 1.0 / (np.mean(time_diffs) / ConversionConstants.MICROSECONDS_PER_SECOND)

        episode_meta = EpisodeMeta(
            is_valid=np.array([True]),
            episode_id=[file_id],
            scenario_type=[location],
            region=[location],
            weather=["unknown"],
            nav_route=None,
            frame_rate=np.array([frame_rate]),
            ego_extent=None,
            meta=[meta_data],
        )

        return DSEpisodeAccessor(
            self.ann_df,
            self.frame_df,
            frame_idx,
            self.episode_length,
            episode_meta,
            self.emap,
        )

    def __getitem__(self, idx: int) -> CoreContainer:
        """
        Returns the episode (CoreContainer with b=1) at idx.

        Returns:
            CoreContainer: CoreContainer with b=1 at idx.
        """
        samples = []  # type: ignore
        ep_iterator = self.get_episode_iterator(idx)
        while True:
            sample = ep_iterator.get_next()
            if sample is None:
                # Aggregate and fix metadata
                cc = CoreContainer.aggregated_time(samples)
                
                # Fix step_meta arrays to proper sizes
                num_frames = len(cc.step_meta.timestamps[0])
                cc.step_meta.frame_ids = np.arange(num_frames)[np.newaxis, :].astype(np.int32)
                cc.step_meta.reward = cc.step_meta.reward[:, :num_frames]
                cc.step_meta.terminated = cc.step_meta.terminated[:, :num_frames]
                cc.step_meta.truncated = cc.step_meta.truncated[:, :num_frames]
                cc.step_meta.truncated[0][-1] = True
                cc.step_meta.info = [[{} for _ in range(num_frames)]]
                
                return cc
            samples.append(sample)


def load_json(json_file: str) -> Dict:
    with open(json_file) as file:
        return json.load(file)

