# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

"""GeoPackage schema creation for NuPlan maps."""

import sqlite3


class GeoPackageSchemaBuilder:
    """Creates GeoPackage metadata and map table schemas."""
    
    def __init__(self, conn: sqlite3.Connection):
        """Initialize schema builder.
        
        Args:
            conn: SQLite database connection
        """
        self.conn = conn
    
    def create_metadata_tables(self):
        """Create GeoPackage metadata tables."""
        cursor = self.conn.cursor()
        
        # Set GeoPackage application_id
        cursor.execute("PRAGMA application_id = 0x47504B47")  # 'GPKG' in hex
        cursor.execute("PRAGMA user_version = 10300")  # GeoPackage version 1.3.0
        
        # Spatial reference system table
        cursor.execute("""
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL,
                description TEXT
            )
        """)
        
        # Add EPSG:4326 (WGS 84 lat/lon)
        cursor.execute("""
            INSERT INTO gpkg_spatial_ref_sys VALUES (
                'WGS 84 geodetic', 4326, 'EPSG', 4326,
                'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AXIS["Latitude",NORTH],AXIS["Longitude",EAST],AUTHORITY["EPSG","4326"]]',
                'WGS84 geographic coordinate system'
            )
        """)
        
        # Add EPSG:32648 (WGS 84 / UTM zone 48N)
        cursor.execute("""
            INSERT INTO gpkg_spatial_ref_sys VALUES (
                'WGS 84 / UTM zone 48N', 32648, 'EPSG', 32648,
                'PROJCS["WGS 84 / UTM zone 48N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",105],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32648"]]',
                'UTM Zone 48N for Singapore'
            )
        """)
        
        # Contents table
        cursor.execute("""
            CREATE TABLE gpkg_contents (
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
        
        # Geometry columns table
        cursor.execute("""
            CREATE TABLE gpkg_geometry_columns (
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
        
        # Extensions table (for R-tree spatial indexes)
        cursor.execute("""
            CREATE TABLE gpkg_extensions (
                table_name TEXT,
                column_name TEXT,
                extension_name TEXT NOT NULL,
                definition TEXT NOT NULL,
                scope TEXT NOT NULL,
                CONSTRAINT ge_tce UNIQUE (table_name, column_name, extension_name)
            )
        """)
        
        # OGR contents table (for GDAL compatibility)
        cursor.execute("""
            CREATE TABLE gpkg_ogr_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                feature_count INTEGER DEFAULT 0
            )
        """)
    
    def create_map_tables(self):
        """Create all map-specific tables required by NuPlan."""
        cursor = self.conn.cursor()
        
        # Baseline paths (lane centerlines)
        cursor.execute("""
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
        
        # Lanes polygons
        cursor.execute("""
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
        
        # Boundaries
        cursor.execute("""
            CREATE TABLE boundaries (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                boundary_type_fid INTEGER,
                creator_id TEXT
            )
        """)
        
        # Crosswalks
        cursor.execute("""
            CREATE TABLE crosswalks (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT
            )
        """)
        
        # Traffic lights
        cursor.execute("""
            CREATE TABLE traffic_lights (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                lane_connector_fid INTEGER
            )
        """)
        
        # Lane connectors
        cursor.execute("""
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
        
        # Stop polygons
        cursor.execute("""
            CREATE TABLE stop_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                stop_polygon_type_fid INTEGER
            )
        """)
        
        # Lane groups polygons (roadblocks)
        cursor.execute("""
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
        
        # Lane group connectors
        cursor.execute("""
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
        
        # Road segments
        cursor.execute("""
            CREATE TABLE road_segments (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
        
        # Intersections
        cursor.execute("""
            CREATE TABLE intersections (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
        
        # Walkways
        cursor.execute("""
            CREATE TABLE walkways (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT
            )
        """)
        
        # Generic drivable areas
        cursor.execute("""
            CREATE TABLE generic_drivable_areas (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
        
        # Carpark areas
        cursor.execute("""
            CREATE TABLE carpark_areas (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                creator_id TEXT,
                name TEXT
            )
        """)
        
        # Gen lane connectors scaled width polygons
        cursor.execute("""
            CREATE TABLE gen_lane_connectors_scaled_width_polygons (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                baseline_path_fid INTEGER,
                lane_connector_fid INTEGER,
                from_edge_fid INTEGER,
                to_edge_fid INTEGER,
                left_boundary_fid INTEGER,
                right_boundary_fid INTEGER
            )
        """)
        
        # Meta table
        cursor.execute("""
            CREATE TABLE meta (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT,
                value TEXT
            )
        """)
        
        # Add coordinate system metadata
        cursor.execute("INSERT INTO meta (key, value) VALUES ('geographicCoordSystem', 'epsg:4326')")
        cursor.execute("INSERT INTO meta (key, value) VALUES ('projectedCoordSystem', 'epsg:32648')")
        cursor.execute("INSERT INTO meta (key, value) VALUES ('X-map_cli-version', '9.17.0')")
    
    def register_geometry_tables(self):
        """Register all geometry tables in gpkg_contents."""
        cursor = self.conn.cursor()
        
        geometry_tables = [
            ('baseline_paths', 'LINESTRING'),
            ('lanes_polygons', 'POLYGON'),
            ('boundaries', 'LINESTRING'),
            ('crosswalks', 'POLYGON'),
            ('traffic_lights', 'POINT'),
            ('lane_connectors', 'LINESTRING'),
            ('lane_groups_polygons', 'POLYGON'),
            ('lane_group_connectors', 'POLYGON'),
            ('road_segments', 'POLYGON'),
            ('stop_polygons', 'POLYGON'),
            ('intersections', 'POLYGON'),
            ('walkways', 'POLYGON'),
            ('generic_drivable_areas', 'POLYGON'),
            ('carpark_areas', 'POLYGON'),
            ('gen_lane_connectors_scaled_width_polygons', 'POLYGON')
        ]
        
        for table_name, geom_type in geometry_tables:
            # Register in gpkg_contents
            cursor.execute("""
                INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id)
                VALUES (?, 'features', ?, 32648)
            """, (table_name, table_name))
            
            # Register in gpkg_geometry_columns
            cursor.execute("""
                INSERT INTO gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id, z, m)
                VALUES (?, 'geom', ?, 32648, 0, 0)
            """, (table_name, geom_type))
            
            # Register in gpkg_ogr_contents
            cursor.execute("""
                INSERT INTO gpkg_ogr_contents (table_name, feature_count)
                VALUES (?, 0)
            """, (table_name,))
