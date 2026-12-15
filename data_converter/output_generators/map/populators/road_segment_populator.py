# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""Road Segment Populator - creates road segment polygons from lane groups."""

import sqlite3
import logging

logger = logging.getLogger(__name__)


class RoadSegmentPopulator:
    """Populates road_segments table from lane_groups_polygons (roadblocks).
    
    Road segments represent drivable areas that are not intersections.
    We use the existing lane_groups_polygons and filter out intersections.
    """
    
    def __init__(self, conn: sqlite3.Connection):
        """Initialize road segment populator.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
        self.cursor = conn.cursor()
    
    def populate(self):
        """Populate road_segments table from all lane groups.
        
        Note: We copy ALL lane groups to road_segments. NuPlan's drivable area
        is the union of (road_segments + intersections + generic_drivable_areas),
        so it doesn't matter if some overlap - the union handles that.
        """
        logger.debug("Populating road_segments...")
        
        # Copy all lane_groups_polygons to road_segments
        # NuPlan's drivable area = union of road_segments, intersections, and generic areas
        # So overlap between road_segments and intersections is not a problem
        self.cursor.execute("""
            INSERT INTO road_segments (fid, geom, creator_id, name)
            SELECT 
                fid,
                geom,
                'core2nuplan' as creator_id,
                'road_segment_' || fid as name
            FROM lane_groups_polygons
        """)
        
        count = self.cursor.rowcount
        
        # Also include lane_group_connectors (roadblocks that were converted
        # to intersection connectors).  Their geometry still represents valid
        # drivable area but they no longer live in lane_groups_polygons.
        self.cursor.execute("""
            INSERT INTO road_segments (fid, geom, creator_id, name)
            SELECT 
                fid,
                geom,
                'core2nuplan' as creator_id,
                'road_segment_' || fid as name
            FROM lane_group_connectors
            WHERE fid NOT IN (SELECT fid FROM road_segments)
        """)
        
        count += self.cursor.rowcount
        logger.debug(f"  Created {count} road segments from lane groups")
        
        self.conn.commit()
