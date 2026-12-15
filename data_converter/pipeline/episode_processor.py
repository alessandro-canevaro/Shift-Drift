# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

from typing import Optional, Tuple, Any

from data_converter.pipeline.conversion_pipeline import ConversionPipeline


class EpisodeProcessor:
    def __init__(self, verbose: bool = False):
        self.pipeline = ConversionPipeline(verbose=verbose)
    
    def process(self, args: Tuple) -> str:
        (
            sample_idx,
            data_source,
            output_root,
            map_root,
            anchor_frame,
            verbose,
            max_dbs
        ) = args
        
        self.pipeline.verbose = verbose
        
        return self.pipeline.process_sample(
            sample_idx=sample_idx,
            data_source=data_source,
            output_root=output_root,
            map_root=map_root,
            anchor_frame_index=anchor_frame
        )


def process_single_deepscenario_to_nuplan(args: Tuple) -> str:
    processor = EpisodeProcessor()
    return processor.process(args)
