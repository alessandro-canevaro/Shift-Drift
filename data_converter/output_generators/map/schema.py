# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""GeoPackage schema builder for NuPlan map format.

This module handles creation of GeoPackage metadata tables and map-specific tables
following the NuPlan specification.
"""

import sqlite3
from typing import List, Tuple


class GeoPackageSchema:
    """Creates and manages GeoPackage schema structure."""
    
    def __init__(self, conn: sqlite3.Connection):
        """Initialize schema builder.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
        self.cursor = conn.cursor()
    
    def create_metadata_tables(self):
        """Create GeoPackage metadata tables (gpkg_*)."""
        # Set GeoPackage application_id (identifies database as valid GeoPackage)
        self.cursor.execute("PRAGMA application_id = 0x47504B47")  # 'GPKG' in hex
        self.cursor.execute("PRAGMA user_version = 10300")  # GeoPackage version 1.3.0
        
        self._create_spatial_ref_sys()
        self._create_contents_table()
        self._create_geometry_columns()
        self._create_extensions_table()
        self._create_ogr_contents()
    
    def _create_spatial_ref_sys(self):
        """Create spatial reference system table with WGS84 and UTM projections."""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL,
                description TEXT
            )
        """)
        
        # Add EPSG:4326 (WGS 84 lat/lon) - standard for NuPlan
        self.cursor.execute("""
            INSERT INTO gpkg_spatial_ref_sys VALUES (
                'WGS 84 geodetic', 4326, 'EPSG', 4326,
                'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AXIS["Latitude",NORTH],AXIS["Longitude",EAST],AUTHORITY["EPSG","4326"]]',
                'WGS84 geographic coordinate system'
            )
        """)
        
        # Add EPSG:32648 (WGS 84 / UTM zone 48N) - for Singapore region
        self.cursor.execute("""
            INSERT INTO gpkg_spatial_ref_sys VALUES (
                'WGS 84 / UTM zone 48N', 32648, 'EPSG', 32648,
                'PROJCS["WGS 84 / UTM zone 48N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",105],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32648"]]',
                'UTM Zone 48N for Singapore'
            )
        """)
    
    def _create_contents_table(self):
        """Create contents table that tracks feature tables."""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL,
                identifier TEXT UNIQUE,
                description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE,
                min_y DOUBLE,
                max_x DOUBLE,
                max_y DOUBLE,
                srs_id INTEGER,
                CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
            )
        """)
    
    def _create_geometry_columns(self):
        """Create geometry columns metadata table."""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS gpkg_geometry_columns (
                table_name TEXT NOT NULL,
                column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL,
                z INTEGER NOT NULL,
                m INTEGER NOT NULL,
                CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
                CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
                CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
            )
        """)
    
    def _create_extensions_table(self):
        """Create extensions table for R-tree spatial indexes."""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS gpkg_extensions (
                table_name TEXT,
                column_name TEXT,
                extension_name TEXT NOT NULL,
                definition TEXT NOT NULL,
                scope TEXT NOT NULL,
                CONSTRAINT ge_tce UNIQUE (table_name, column_name, extension_name)
            )
        """)
    
    def _create_ogr_contents(self):
        """Create OGR/GDAL compatibility table for feature counts."""
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS gpkg_ogr_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                feature_count INTEGER DEFAULT 0
            )
        """)
    
    def register_feature_table(self, table_name: str, geometry_type: str, 
                              srs_id: int = 32648, has_z: bool = False, has_m: bool = False):
        """Register a feature table in GeoPackage metadata.
        
        Args:
            table_name: Name of the feature table
            geometry_type: Geometry type (LINESTRING, POLYGON, POINT, etc.)
            srs_id: Spatial reference system ID (default: 32648 for UTM Zone 48N)
            has_z: Whether geometry has Z coordinate
            has_m: Whether geometry has M (measure) coordinate
        """
        # Register in gpkg_contents
        self.cursor.execute("""
            INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id)
            VALUES (?, 'features', ?, ?)
        """, (table_name, table_name, srs_id))
        
        # Register in gpkg_geometry_columns
        self.cursor.execute("""
            INSERT INTO gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id, z, m)
            VALUES (?, 'geom', ?, ?, ?, ?)
        """, (table_name, geometry_type, srs_id, 1 if has_z else 0, 1 if has_m else 0))
        
        # Register in gpkg_ogr_contents
        self.cursor.execute("""
            INSERT INTO gpkg_ogr_contents (table_name, feature_count)
            VALUES (?, 0)
        """, (table_name,))


class MapSchema:
    """Creates NuPlan-specific map tables."""
    
    def __init__(self, conn: sqlite3.Connection):
        """Initialize map schema builder.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
        self.cursor = conn.cursor()
        self.gpkg = GeoPackageSchema(conn)
    
    def create_all_tables(self):
        """Create all map tables with proper GeoPackage registration."""
        # Create GeoPackage metadata first
        self.gpkg.create_metadata_tables()
        
        # Create map-specific tables
        self._create_baseline_paths()
        self._create_lanes_polygons()
        self._create_boundaries()
        self._create_crosswalks()
        self._create_traffic_lights()
        self._create_lane_groups()
        self._create_lane_group_connectors()
        self._create_intersections()
        self._create_lane_connectors()
        self._create_gen_lane_connectors_scaled_width()
        self._create_stop_polygons()
        self._create_road_segments()
        self._create_walkways()
        self._create_carpark_areas()
        self._create_generic_drivable_areas()
        self._create_meta()
        
        # Register all feature tables
        self._register_feature_tables()
    
    def _create_baseline_paths(self):
        """Create baseline_paths table (lane centerlines)."""
        self.cursor.execute("""
            CREATE TABLE baseline_paths (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                path_type_fid INTEGER,
                creator_id TEXT,
                lane_fid INTEGER,
                lane_connector_fid INTEGER,
                dubins_node_fids TEXT
            )
        """)
    
    def _create_lanes_polygons(self):
        """Create lanes_polygons table."""
        self.cursor.execute("""
            CREATE TABLE lanes_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                lane_group_fid INTEGER,
                lane_fid INTEGER,
                lane_index INTEGER,
                creator_id TEXT,
                name TEXT,
                road_type_fid INTEGER,
                lane_type_fid INTEGER,
                width REAL,
                speed_limit_mps REAL,
                left_boundary_fid INTEGER,
                right_boundary_fid INTEGER
            )
        """)
    
    def _create_boundaries(self):
        """Create boundaries table."""
        self.cursor.execute("""
            CREATE TABLE boundaries (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                boundary_type_fid INTEGER,
                creator_id TEXT
            )
        """)
    
    def _create_crosswalks(self):
        """Create crosswalks table."""
        self.cursor.execute("""
            CREATE TABLE crosswalks (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT
            )
        """)
    
    def _create_traffic_lights(self):
        """Create traffic_lights table."""
        self.cursor.execute("""
            CREATE TABLE traffic_lights (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                lane_connector_fid INTEGER
            )
        """)
    
    def _create_lane_groups(self):
        """Create lane_groups_polygons table (roadblocks)."""
        self.cursor.execute("""
            CREATE TABLE lane_groups_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                left_boundary_fid INTEGER,
                right_boundary_fid INTEGER,
                from_edge_fid INTEGER,
                to_edge_fid INTEGER
            )
        """)
    
    def _create_lane_group_connectors(self):
        """Create lane_group_connectors table."""
        self.cursor.execute("""
            CREATE TABLE lane_group_connectors (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                intersection_fid INTEGER,
                from_lane_group_fid INTEGER,
                to_lane_group_fid INTEGER,
                creator_id TEXT,
                from_edge_fid INTEGER,
                to_edge_fid INTEGER,
                left_boundary_fid INTEGER,
                right_boundary_fid INTEGER
            )
        """)
    
    def _create_intersections(self):
        """Create intersections table."""
        self.cursor.execute("""
            CREATE TABLE intersections (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
    
    def _create_lane_connectors(self):
        """Create lane_connectors table."""
        self.cursor.execute("""
            CREATE TABLE lane_connectors (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                exit_lane_group_fid INTEGER,
                exit_lane_fid INTEGER,
                entry_lane_group_fid INTEGER,
                lane_group_connector_fid INTEGER,
                entry_lane_fid INTEGER,
                intersection_fid INTEGER,
                turn_type_fid INTEGER,
                bulb_fids TEXT,
                traffic_light_stop_line_fids TEXT,
                overlap INTEGER,
                creator_id TEXT,
                reflector_side_fid INTEGER,
                left_has_reflectors INTEGER,
                right_has_reflectors INTEGER,
                speed_limit_mps REAL
            )
        """)
    
    def _create_gen_lane_connectors_scaled_width(self):
        """Create gen_lane_connectors_scaled_width_polygons table (required by NuPlan)."""
        self.cursor.execute("""
            CREATE TABLE gen_lane_connectors_scaled_width_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                baseline_path_fid INTEGER,
                lane_connector_fid INTEGER,
                from_edge_fid INTEGER,
                to_edge_fid INTEGER,
                left_boundary_fid INTEGER,
                right_boundary_fid INTEGER,
                creator_id TEXT
            )
        """)
    
    def _create_stop_polygons(self):
        """Create stop_polygons table."""
        self.cursor.execute("""
            CREATE TABLE stop_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                stop_polygon_type_fid INTEGER
            )
        """)
    
    def _create_road_segments(self):
        """Create road_segments table."""
        self.cursor.execute("""
            CREATE TABLE road_segments (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
    
    def _create_walkways(self):
        """Create walkways table."""
        self.cursor.execute("""
            CREATE TABLE walkways (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT
            )
        """)
    
    def _create_carpark_areas(self):
        """Create carpark_areas table."""
        self.cursor.execute("""
            CREATE TABLE carpark_areas (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
    
    def _create_generic_drivable_areas(self):
        """Create generic_drivable_areas table."""
        self.cursor.execute("""
            CREATE TABLE generic_drivable_areas (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
    
    def _create_meta(self):
        """Create meta table for map metadata."""
        self.cursor.execute("""
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
    
    def _register_feature_tables(self):
        """Register all feature tables in GeoPackage metadata."""
        # Tables with LINESTRING geometry (UTM Zone 48N coordinates)
        for table in ['baseline_paths', 'boundaries', 'lane_connectors']:
            self.gpkg.register_feature_table(table, 'LINESTRING', srs_id=32648)
        
        # Tables with POLYGON geometry (UTM Zone 48N coordinates)
        for table in ['lanes_polygons', 'crosswalks', 'lane_groups_polygons',
                     'lane_group_connectors', 'intersections', 'stop_polygons',
                     'road_segments', 'walkways', 'carpark_areas', 
                     'generic_drivable_areas', 'gen_lane_connectors_scaled_width_polygons']:
            self.gpkg.register_feature_table(table, 'POLYGON', srs_id=32648)
        
        # Tables with POINT geometry (UTM Zone 48N coordinates)
        for table in ['traffic_lights']:
            self.gpkg.register_feature_table(table, 'POINT', srs_id=32648)
    
    def populate_meta(self, map_name: str, map_version: str = "1.0.0"):
        """Populate meta table with map metadata.
        
        Args:
            map_name: Name for the map (location identifier)
            map_version: Version string for the map
        """
        metadata_items = [
            ("map_name", map_name),
            ("version", map_version),
            ("creator", "core2nuplan"),
            ("timestamp", "2024-01-01"),
            ("geographicCoordSystem", "epsg:4326"),  # Critical for NuPlan
            ("projectedCoordSystem", "epsg:32648"),  # Critical for NuPlan
            ("X-map_cli-version", "9.17.0"),  # Matches official NuPlan maps
            ("originX", "0.0"),
            ("originY", "0.0"),
            ("originZ", "0.0")
        ]
        
        for key, value in metadata_items:
            self.cursor.execute("""
                INSERT INTO meta (key, value)
                VALUES (?, ?)
            """, (key, value))
