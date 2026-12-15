# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

import logging
from typing import Optional, List, Tuple
from pathlib import Path

from bevad_sim.data_interface.core_container import CoreContainer

from data_converter.output_generators.preprocessing.interpolation import TemporalInterpolator
from data_converter.output_generators.core2nuplan import convert_core_to_nuplan
from data_converter.input_parsers.utils.transform import InitOdometry, SelectEgo
from data_converter.config.constants import get_city_abbreviation
from data_converter.config.constants import FrequencyConfig, PathConfig, ConversionConstants
from data_converter.common.exceptions import RouteGenerationError

logger = logging.getLogger(__name__)


class PipelineStage:
    @staticmethod
    def load_episode(data_source, sample_idx: int) -> CoreContainer:
        return data_source[sample_idx]
    
    @staticmethod
    def validate_episode(episode: CoreContainer, sample_idx: int) -> Optional[str]:
        if episode.world_state is None or episode.world_state.shape[2] == 0:
            episode_id = episode.episode_meta.episode_id[0]
            region = episode.episode_meta.region[0]
            return f"Skipped {region}/{episode_id} - no agents in world state"
        return None
    
    @staticmethod
    def select_ego_vehicles(episode: CoreContainer) -> List[CoreContainer]:
        return SelectEgo(min_vel=ConversionConstants.MIN_EGO_VELOCITY_MS)(episode)
    
    @staticmethod
    def interpolate_to_target_frequency(ep: CoreContainer) -> CoreContainer:
        freq = FrequencyConfig()
        interpolated = TemporalInterpolator.interpolate_to_frequency(
            ep, target_frequency_hz=freq.TARGET_HZ, source_frequency_hz=freq.SOURCE_HZ
        )
        return InitOdometry()(interpolated)
    
    @staticmethod
    def compute_anchor_frame(core: CoreContainer, anchor_frame_index: Optional[int]) -> int:
        if anchor_frame_index is None:
            return core.shape[1] // 2
        return anchor_frame_index
    
    @staticmethod
    def generate_output_path(
        output_root: str, 
        city_name: str, 
        episode_id: str
    ) -> Path:
        city_abbrev = get_city_abbreviation(city_name)
        city_output_dir = Path(output_root) / city_name
        city_output_dir.mkdir(parents=True, exist_ok=True)
        return city_output_dir / f"{city_abbrev}_{episode_id}.db"
    
    @staticmethod
    def convert_to_nuplan(
        core: CoreContainer,
        output_db: Path,
        map_root: str,
        anchor_frame: int
    ) -> None:
        convert_core_to_nuplan(
            core=core,
            output_path=str(output_db),
            coordinate_offset=(0.0, 0.0),
            map_root=map_root,
            map_version=PathConfig.MAP_VERSION,
            anchor_frame_index=anchor_frame
        )


class ConversionPipeline:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.stage = PipelineStage()
    
    def log(self, sample_idx: int, message: str, level: str = "info") -> None:
        if self.verbose:
            log_func = getattr(logger, level)
            log_func(f"[Sample {sample_idx}] {message}")
    
    def process_sample(
        self,
        sample_idx: int,
        data_source,
        output_root: str,
        map_root: str,
        anchor_frame_index: Optional[int]
    ) -> str:
        self.log(sample_idx, "Loading DeepScenario data...")
        episode = self.stage.load_episode(data_source, sample_idx)
        
        error = self.stage.validate_episode(episode, sample_idx)
        if error:
            return error
        
        self.log(sample_idx, f"Episode ID: {episode.episode_meta.episode_id[0]}")
        self.log(sample_idx, "Applying DeepScenario transformations...")
        
        ego_episodes = self.stage.select_ego_vehicles(episode)
        if len(ego_episodes) == 0:
            episode_id = episode.episode_meta.episode_id[0]
            region = episode.episode_meta.region[0]
            return f"Skipped {region}/{episode_id} - no suitable ego found"
        
        self.log(sample_idx, f"Found {len(ego_episodes)} ego episodes")
        
        success_count = 0
        errors = []
        
        for ep_idx, ep in enumerate(ego_episodes):
            self.log(sample_idx, f"  Processing ego episode {ep_idx + 1}/{len(ego_episodes)}...")
            
            try:
                result = self._process_single_ego_episode(
                    ep, sample_idx, output_root, map_root, anchor_frame_index
                )
                if result:
                    success_count += 1
                    episode_id = ep.episode_meta.episode_id[0]
                    city_name = ep.episode_meta.region[0]
                    self.log(sample_idx, f"  ✓ Completed: {city_name}/{episode_id}")
            except Exception as e:
                error_msg = self._handle_conversion_error(e, ep)
                if error_msg:
                    errors.append(error_msg)
                    self.log(sample_idx, f"  ⊘ {error_msg}", "warning")
                else:
                    raise
        
        return self._build_result_message(sample_idx, success_count, errors)
    
    def _process_single_ego_episode(
        self,
        ep: CoreContainer,
        sample_idx: int,
        output_root: str,
        map_root: str,
        anchor_frame_index: Optional[int]
    ) -> bool:
        episode_id = ep.episode_meta.episode_id[0]
        city_name = ep.episode_meta.region[0]
        
        self.log(sample_idx, f"  Interpolating from 12.5Hz to 20Hz...")
        interpolated_core = self.stage.interpolate_to_target_frequency(ep)
        
        anchor = self.stage.compute_anchor_frame(interpolated_core, anchor_frame_index)
        output_db = self.stage.generate_output_path(output_root, city_name, episode_id)
        
        self.log(sample_idx, f"  Converting to NuPlan DB: {output_db}")
        
        try:
            self.stage.convert_to_nuplan(interpolated_core, output_db, map_root, anchor)
            return True
        except Exception as e:
            # Clean up partially created DB file on error
            if output_db.exists():
                output_db.unlink()
                self.log(sample_idx, f"  Cleaned up partial DB file: {output_db}", "debug")
            raise
    
    def _handle_conversion_error(self, error: Exception, ep: CoreContainer) -> Optional[str]:
        episode_id = ep.episode_meta.episode_id[0]
        city_name = ep.episode_meta.region[0]
        
        if isinstance(error, (ValueError, RouteGenerationError)):
            error_str = str(error).lower()
            if "route" in error_str or "lane" in error_str:
                return f"Skipped {city_name}/{episode_id} - {str(error)}"
        return None
    
    def _build_result_message(
        self, 
        sample_idx: int, 
        success_count: int, 
        errors: List[str]
    ) -> str:
        if success_count > 0:
            result = f"✓ Converted {success_count} episode(s) from sample {sample_idx}"
            if errors:
                result += f" ({len(errors)} errors)"
            return result
        elif errors:
            return "\n".join(errors)
        return f"Skipped sample {sample_idx} - no valid episodes"
