# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""NuPlan database schema creation."""

import sqlite3


class NuPlanSchemaBuilder:
    """Creates NuPlan database schema for scenario data."""
    
    def __init__(self, conn: sqlite3.Connection):
        """Initialize schema builder.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
    
    def create_all_tables(self):
        """Create all NuPlan database tables and indexes."""
        self._create_tables()
        self._create_indexes()
        self.conn.commit()
    
    def _create_tables(self):
        """Create all database tables."""
        cursor = self.conn.cursor()
        
        # Category table
        cursor.execute("""
            CREATE TABLE category (
                token BLOB NOT NULL,
                name VARCHAR(64),
                description TEXT,
                PRIMARY KEY (token)
            )
        """)
        
        # Log table
        cursor.execute("""
            CREATE TABLE log (
                token BLOB NOT NULL,
                vehicle_name VARCHAR(64),
                date VARCHAR(64),
                timestamp INTEGER,
                logfile VARCHAR(64),
                location VARCHAR(64),
                map_version VARCHAR(64),
                PRIMARY KEY (token)
            )
        """)
        
        # Lidar table
        cursor.execute("""
            CREATE TABLE lidar (
                token BLOB NOT NULL,
                log_token BLOB NOT NULL,
                channel VARCHAR(64),
                model VARCHAR(64),
                translation BLOB,
                rotation BLOB,
                PRIMARY KEY (token),
                FOREIGN KEY(log_token) REFERENCES log (token)
            )
        """)
        
        # Ego pose table
        cursor.execute("""
            CREATE TABLE ego_pose (
                token BLOB NOT NULL,
                timestamp INTEGER,
                x FLOAT,
                y FLOAT,
                z FLOAT,
                qw FLOAT,
                qx FLOAT,
                qy FLOAT,
                qz FLOAT,
                vx FLOAT,
                vy FLOAT,
                vz FLOAT,
                acceleration_x FLOAT,
                acceleration_y FLOAT,
                acceleration_z FLOAT,
                angular_rate_x FLOAT,
                angular_rate_y FLOAT,
                angular_rate_z FLOAT,
                epsg INTEGER,
                log_token BLOB NOT NULL,
                PRIMARY KEY (token),
                FOREIGN KEY(log_token) REFERENCES log (token)
            )
        """)
        
        # Track table
        cursor.execute("""
            CREATE TABLE track (
                token BLOB NOT NULL,
                category_token BLOB NOT NULL,
                width FLOAT,
                length FLOAT,
                height FLOAT,
                PRIMARY KEY (token),
                FOREIGN KEY(category_token) REFERENCES category (token)
            )
        """)
        
        # Scene table
        cursor.execute("""
            CREATE TABLE scene (
                token BLOB NOT NULL,
                log_token BLOB NOT NULL,
                name TEXT,
                goal_ego_pose_token BLOB,
                roadblock_ids TEXT,
                PRIMARY KEY (token),
                FOREIGN KEY(log_token) REFERENCES log (token),
                FOREIGN KEY(goal_ego_pose_token) REFERENCES ego_pose (token)
            )
        """)
        
        # Lidar PC table
        cursor.execute("""
            CREATE TABLE lidar_pc (
                token BLOB NOT NULL,
                next_token BLOB,
                prev_token BLOB,
                ego_pose_token BLOB NOT NULL,
                lidar_token BLOB NOT NULL,
                scene_token BLOB,
                filename VARCHAR(128),
                timestamp INTEGER,
                PRIMARY KEY (token),
                FOREIGN KEY(next_token) REFERENCES lidar_pc (token),
                FOREIGN KEY(prev_token) REFERENCES lidar_pc (token),
                FOREIGN KEY(ego_pose_token) REFERENCES ego_pose (token),
                FOREIGN KEY(lidar_token) REFERENCES lidar (token),
                FOREIGN KEY(scene_token) REFERENCES scene (token)
            )
        """)
        
        # Lidar box table
        cursor.execute("""
            CREATE TABLE lidar_box (
                token BLOB NOT NULL,
                lidar_pc_token BLOB NOT NULL,
                track_token BLOB NOT NULL,
                next_token BLOB,
                prev_token BLOB,
                x FLOAT,
                y FLOAT,
                z FLOAT,
                width FLOAT,
                length FLOAT,
                height FLOAT,
                vx FLOAT,
                vy FLOAT,
                vz FLOAT,
                yaw FLOAT,
                confidence FLOAT,
                PRIMARY KEY (token),
                FOREIGN KEY(lidar_pc_token) REFERENCES lidar_pc (token),
                FOREIGN KEY(track_token) REFERENCES track (token),
                FOREIGN KEY(next_token) REFERENCES lidar_box (token),
                FOREIGN KEY(prev_token) REFERENCES lidar_box (token)
            )
        """)
        
        # Traffic light status table
        cursor.execute("""
            CREATE TABLE traffic_light_status (
                token BLOB NOT NULL,
                lidar_pc_token BLOB NOT NULL,
                lane_connector_id INTEGER,
                status VARCHAR(8),
                PRIMARY KEY (token),
                FOREIGN KEY(lidar_pc_token) REFERENCES lidar_pc (token)
            )
        """)
        
        # Scenario tag table
        cursor.execute("""
            CREATE TABLE scenario_tag (
                token BLOB NOT NULL,
                lidar_pc_token BLOB NOT NULL,
                type TEXT,
                agent_track_token BLOB,
                PRIMARY KEY (token),
                FOREIGN KEY(lidar_pc_token) REFERENCES lidar_pc (token),
                FOREIGN KEY(agent_track_token) REFERENCES track (token)
            )
        """)
    
    def _create_indexes(self):
        """Create all database indexes for query performance."""
        cursor = self.conn.cursor()
        
        cursor.execute("CREATE INDEX ix_lidar_log_token ON lidar (log_token)")
        cursor.execute("CREATE INDEX ix_ego_pose_log_token ON ego_pose (log_token)")
        cursor.execute("CREATE INDEX ix_lidar_pc_next_token ON lidar_pc (next_token)")
        cursor.execute("CREATE INDEX ix_lidar_pc_prev_token ON lidar_pc (prev_token)")
        cursor.execute("CREATE INDEX ix_lidar_pc_ego_pose_token ON lidar_pc (ego_pose_token)")
        cursor.execute("CREATE INDEX ix_lidar_pc_lidar_token ON lidar_pc (lidar_token)")
        cursor.execute("CREATE INDEX ix_lidar_pc_scene_token ON lidar_pc (scene_token)")
        cursor.execute("CREATE INDEX ix_lidar_box_lidar_pc_token ON lidar_box (lidar_pc_token)")
        cursor.execute("CREATE INDEX ix_lidar_box_track_token ON lidar_box (track_token)")
        cursor.execute("CREATE INDEX ix_lidar_box_next_token ON lidar_box (next_token)")
        cursor.execute("CREATE INDEX ix_lidar_box_prev_token ON lidar_box (prev_token)")
        cursor.execute("CREATE INDEX ix_sceneario_tag_lidar_pc_token ON scenario_tag (lidar_pc_token)")
        cursor.execute("CREATE INDEX ix_sceneario_tag_agent_track_token ON scenario_tag (agent_track_token)")
        cursor.execute("CREATE INDEX ix_track_category_token ON track (category_token)")
        cursor.execute("CREATE INDEX ix_track_width_length_height ON track (width, length, height)")
        cursor.execute("CREATE INDEX ix_scene_goal_ego_pose_token ON scene (goal_ego_pose_token)")
        cursor.execute("CREATE INDEX ix_scene_log_token ON scene (log_token)")
