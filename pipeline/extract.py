"""
Data extraction module for truck delay prediction ETL pipeline.

This module handles extraction of data from PostgreSQL and MySQL databases.
"""

import pandas as pd
from typing import Dict, Optional
import warnings

from config.database_config import (
    get_postgres_connection,
    get_mysql_connection,
    get_db_connection,
    close_connection,
    DatabaseConfig
)
from utils.logger import setup_logger

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def extract_routes_details() -> pd.DataFrame:
    """
    Extract route details from database.

    Returns:
        pd.DataFrame: Routes details with columns:
            - route_id
            - origin_id
            - destination_id
            - distance
            - average_hours
    """
    db_type = "SQLite" if DatabaseConfig.USE_SQLITE else "PostgreSQL"
    logger.info(f"Extracting routes details from {db_type}...")

    connection = None
    try:
        connection = get_db_connection()

        # Create sample data if using SQLite and table doesn't exist
        if DatabaseConfig.USE_SQLITE:
            _create_sample_tables_if_not_exist(connection)

        query = "SELECT * FROM routes_details"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from routes_details")
        return df
    except Exception as e:
        logger.error(f"Failed to extract routes details: {e}")
        raise
    finally:
        close_connection(connection)


def extract_routes_weather() -> pd.DataFrame:
    """
    Extract route weather data from database.

    Returns:
        pd.DataFrame: Route weather data with columns:
            - route_id
            - Date (datetime)
            - temp, wind_speed, description, precip
            - humidity, visibility, pressure
    """
    db_type = "SQLite" if DatabaseConfig.USE_SQLITE else "PostgreSQL"
    logger.info(f"Extracting routes weather from {db_type}...")

    connection = None
    try:
        connection = get_db_connection()

        # Create sample data if using SQLite and table doesn't exist
        if DatabaseConfig.USE_SQLITE:
            _create_sample_tables_if_not_exist(connection)

        query = "SELECT * FROM routes_weather"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from routes_weather")
        return df
    except Exception as e:
        logger.error(f"Failed to extract routes weather: {e}")
        raise
    finally:
        close_connection(connection)


def extract_truck_details() -> pd.DataFrame:
    """
    Extract truck details from database.

    Returns:
        pd.DataFrame: Truck details with columns:
            - truck_id
            - truck_age
            - load_capacity_pounds
            - mileage_mpg
            - fuel_type
    """
    logger.info("Extracting truck details...")

    if DatabaseConfig.USE_SQLITE:
        logger.info("Using SQLite mode - extracting from SQLite database")
        connection = None
        try:
            connection = get_db_connection()
            _create_sample_tables_if_not_exist(connection)
            query = "SELECT * FROM truck_details"
            df = pd.read_sql_query(query, connection)
            logger.info(f"Extracted {len(df)} rows from truck_details")
            return df
        except Exception as e:
            logger.error(f"Failed to extract truck details: {e}")
            raise
        finally:
            close_connection(connection)

    connection = None
    try:
        connection = get_mysql_connection()
        query = "SELECT * FROM truck_details"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from truck_details")
        return df
    except Exception as e:
        logger.error(f"Failed to extract truck details: {e}")
        raise
    finally:
        close_connection(connection)


def extract_traffic_details() -> pd.DataFrame:
    """
    Extract traffic details from database.

    Returns:
        pd.DataFrame: Traffic details with columns:
            - route_id
            - date
            - hour
            - no_of_vehicles
            - accident
    """
    logger.info("Extracting traffic details...")

    if DatabaseConfig.USE_SQLITE:
        logger.info("Using SQLite mode - extracting from SQLite database")
        connection = None
        try:
            connection = get_db_connection()
            _create_sample_tables_if_not_exist(connection)
            query = "SELECT * FROM traffic_details"
            df = pd.read_sql_query(query, connection)
            logger.info(f"Extracted {len(df)} rows from traffic_details")
            return df
        except Exception as e:
            logger.error(f"Failed to extract traffic details: {e}")
            raise
        finally:
            close_connection(connection)

    connection = None
    try:
        connection = get_mysql_connection()
        query = "SELECT * FROM traffic_details"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from traffic_details")
        return df
    except Exception as e:
        logger.error(f"Failed to extract traffic details: {e}")
        raise
    finally:
        close_connection(connection)


def extract_driver_details() -> pd.DataFrame:
    """
    Extract driver details from database.

    Returns:
        pd.DataFrame: Driver details with columns:
            - driver_id, name, gender, age, experience
            - driving_style, ratings, vehicle_no, average_speed_mph
    """
    logger.info("Extracting driver details...")

    if DatabaseConfig.USE_SQLITE:
        logger.info("Using SQLite mode - extracting from SQLite database")
        connection = None
        try:
            connection = get_db_connection()
            _create_sample_tables_if_not_exist(connection)
            query = "SELECT * FROM drivers_details"
            df = pd.read_sql_query(query, connection)
            logger.info(f"Extracted {len(df)} rows from drivers_details")
            return df
        except Exception as e:
            logger.error(f"Failed to extract driver details: {e}")
            raise
        finally:
            close_connection(connection)

    connection = None
    try:
        connection = get_mysql_connection()
        query = "SELECT * FROM drivers_details"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from drivers_details")
        return df
    except Exception as e:
        logger.error(f"Failed to extract driver details: {e}")
        raise
    finally:
        close_connection(connection)


def extract_city_weather() -> pd.DataFrame:
    """
    Extract city weather data from database.

    Returns:
        pd.DataFrame: City weather data with columns:
            - city_id, date, hour
            - temp, wind_speed, description, precip
            - humidity, visibility, pressure
    """
    logger.info("Extracting city weather...")

    if DatabaseConfig.USE_SQLITE:
        logger.info("Using SQLite mode - extracting from SQLite database")
        connection = None
        try:
            connection = get_db_connection()
            _create_sample_tables_if_not_exist(connection)
            query = "SELECT * FROM city_weather"
            df = pd.read_sql_query(query, connection)
            logger.info(f"Extracted {len(df)} rows from city_weather")
            return df
        except Exception as e:
            logger.error(f"Failed to extract city weather: {e}")
            raise
        finally:
            close_connection(connection)

    connection = None
    try:
        connection = get_mysql_connection()
        query = "SELECT * FROM city_weather"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from city_weather")
        return df
    except Exception as e:
        logger.error(f"Failed to extract city weather: {e}")
        raise
    finally:
        close_connection(connection)


def extract_schedule_data() -> pd.DataFrame:
    """
    Extract truck schedule data from database.

    Returns:
        pd.DataFrame: Truck schedule data with columns:
            - truck_id, route_id
            - departure_date, estimated_arrival
            - delay
    """
    logger.info("Extracting truck schedule data...")

    if DatabaseConfig.USE_SQLITE:
        logger.info("Using SQLite mode - extracting from SQLite database")
        connection = None
        try:
            connection = get_db_connection()
            _create_sample_tables_if_not_exist(connection)
            query = "SELECT * FROM truck_schedule_data"
            df = pd.read_sql_query(query, connection)
            logger.info(f"Extracted {len(df)} rows from truck_schedule_data")
            return df
        except Exception as e:
            logger.error(f"Failed to extract truck schedule data: {e}")
            raise
        finally:
            close_connection(connection)

    connection = None
    try:
        connection = get_mysql_connection()
        query = "SELECT * FROM truck_schedule_data"
        df = pd.read_sql_query(query, connection)
        logger.info(f"Extracted {len(df)} rows from truck_schedule_data")
        return df
    except Exception as e:
        logger.error(f"Failed to extract truck schedule data: {e}")
        raise
    finally:
        close_connection(connection)


def extract_all_data(save_raw: bool = False, output_dir: str = 'data/raw') -> Dict[str, pd.DataFrame]:
    """
    Extract all data from both PostgreSQL and MySQL databases.

    Args:
        save_raw: Whether to save raw data to CSV files
        output_dir: Directory to save raw data files

    Returns:
        Dict[str, pd.DataFrame]: Dictionary containing all extracted DataFrames
            with keys: routes_df, routes_weather, truck_df, traffic_df,
                      driver_df, weather_df, schedule_df
    """
    logger.info("Starting data extraction from all sources...")

    # Extract from PostgreSQL
    routes_df = extract_routes_details()
    routes_weather = extract_routes_weather()

    # Extract from MySQL
    truck_df = extract_truck_details()
    traffic_df = extract_traffic_details()
    driver_df = extract_driver_details()
    weather_df = extract_city_weather()
    schedule_df = extract_schedule_data()

    # Store in dictionary
    data_dict = {
        'routes_df': routes_df,
        'routes_weather': routes_weather,
        'truck_df': truck_df,
        'traffic_df': traffic_df,
        'driver_df': driver_df,
        'weather_df': weather_df,
        'schedule_df': schedule_df
    }

    # Optionally save raw data
    if save_raw:
        from pathlib import Path
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving raw data to {output_dir}...")
        for name, df in data_dict.items():
            filepath = Path(output_dir) / f"{name}.csv"
            df.to_csv(filepath, index=False)
            logger.info(f"Saved {name} to {filepath}")

    logger.info("Data extraction completed successfully")
    logger.info(f"Total datasets extracted: {len(data_dict)}")

    return data_dict


def _create_sample_tables_if_not_exist(connection):
    """
    Create comprehensive sample tables with full dummy data for complete pipeline testing.
    """
    import numpy as np
    from datetime import datetime, timedelta
    import random

    # Set seeds for reproducibility
    np.random.seed(42)
    random.seed(42)

    cursor = connection.cursor()

    # Check if tables exist
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    existing_tables = [row[0] for row in cursor.fetchall()]

    # 1. Routes Details
    if 'routes_details' not in existing_tables:
        logger.info("Creating comprehensive routes_details table...")

        cursor.execute('''
            CREATE TABLE routes_details (
                route_id TEXT PRIMARY KEY,
                origin_id TEXT,
                destination_id TEXT,
                distance REAL,
                average_hours REAL
            )
        ''')

        sample_routes = [
            ('R001', 'NYC', 'BOS', 215.0, 4.5),
            ('R002', 'NYC', 'WAS', 225.0, 4.2),
            ('R003', 'BOS', 'PHI', 310.0, 5.8),
            ('R004', 'CHI', 'DET', 280.0, 5.0),
            ('R005', 'LA', 'SF', 380.0, 6.5)
        ]

        cursor.executemany(
            'INSERT INTO routes_details VALUES (?, ?, ?, ?, ?)',
            sample_routes
        )
        logger.info(f"Inserted {len(sample_routes)} routes")

    # 2. Routes Weather
    if 'routes_weather' not in existing_tables:
        logger.info("Creating comprehensive routes_weather table...")

        cursor.execute('''
            CREATE TABLE routes_weather (
                route_id TEXT,
                Date TEXT,
                temp REAL,
                wind_speed REAL,
                description TEXT,
                precip REAL,
                humidity REAL,
                visibility REAL,
                pressure REAL
            )
        ''')

        # Generate 180 days of weather data for each route
        routes = ['R001', 'R002', 'R003', 'R004', 'R005']
        base_date = datetime.now() - timedelta(days=180)

        sample_weather = []
        for route in routes:
            for day in range(180):
                date = base_date + timedelta(days=day)
                # Seasonal temperature variation
                day_of_year = date.timetuple().tm_yday
                seasonal_temp = 20 + 15 * np.sin(2 * np.pi * day_of_year / 365)

                sample_weather.append((
                    route,
                    date.strftime('%Y-%m-%d'),
                    round(seasonal_temp + np.random.normal(0, 8), 1),
                    round(np.random.gamma(2, 3), 1),  # wind_speed
                    np.random.choice(['Clear', 'Cloudy', 'Rainy', 'Snowy'], p=[0.5, 0.3, 0.15, 0.05]),
                    round(np.random.exponential(2), 1),  # precip
                    round(np.random.normal(65, 15), 1),  # humidity
                    round(15 - np.random.exponential(1), 1),  # visibility
                    round(np.random.normal(30.0, 0.5), 2)  # pressure
                ))

        cursor.executemany(
            'INSERT INTO routes_weather VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            sample_weather
        )
        logger.info(f"Inserted {len(sample_weather)} weather records")

    # 3. Truck Schedule Data (This is the key table for generating training data)
    if 'truck_schedule_data' not in existing_tables:
        logger.info("Creating comprehensive truck_schedule_data table...")

        cursor.execute('''
            CREATE TABLE truck_schedule_data (
                truck_id TEXT,
                route_id TEXT,
                departure_date TEXT,
                estimated_arrival TEXT,
                delay INTEGER
            )
        ''')

        # Generate 15,000 truck schedules
        schedules = []
        route_base_hours = {'R001': 4.5, 'R002': 4.2, 'R003': 5.8, 'R004': 5.0, 'R005': 6.5}

        for i in range(15000):
            truck_id = f'T{i+1:05d}'
            route_id = np.random.choice(['R001', 'R002', 'R003', 'R004', 'R005'])

            # Random departure in past 6 months
            departure = datetime.now() - timedelta(days=random.randint(0, 180))

            # Calculate arrival time
            base_hours = route_base_hours[route_id]
            travel_hours = base_hours + np.random.normal(0, 0.5)
            arrival = departure + timedelta(hours=max(2, travel_hours))

            # Generate delay based on realistic factors (simplified)
            delay_prob = 0.15  # Base 15% delay rate
            # Add some randomness for now - will be enhanced by transform pipeline
            delay = 1 if np.random.random() < delay_prob else 0

            schedules.append((
                truck_id,
                route_id,
                departure.strftime('%Y-%m-%d %H:%M:%S'),
                arrival.strftime('%Y-%m-%d %H:%M:%S'),
                delay
            ))

        cursor.executemany(
            'INSERT INTO truck_schedule_data VALUES (?, ?, ?, ?, ?)',
            schedules
        )
        logger.info(f"Inserted {len(schedules)} truck schedules")

    # 4. Truck Details
    if 'truck_details' not in existing_tables:
        logger.info("Creating truck_details table...")

        cursor.execute('''
            CREATE TABLE truck_details (
                truck_id TEXT PRIMARY KEY,
                truck_age INTEGER,
                load_capacity_pounds INTEGER,
                mileage_mpg REAL,
                fuel_type TEXT
            )
        ''')

        trucks = []
        for i in range(1, 10001):  # Create 10k trucks to cover all possible truck_ids
            trucks.append((
                f'T{i:05d}',
                random.randint(1, 15),  # truck_age
                random.randint(20000, 80000),  # capacity
                round(random.uniform(4.0, 12.0), 1),  # mileage
                np.random.choice(['Diesel', 'Hybrid', 'Electric'], p=[0.75, 0.20, 0.05])
            ))

        cursor.executemany(
            'INSERT INTO truck_details VALUES (?, ?, ?, ?, ?)',
            trucks
        )
        logger.info(f"Inserted {len(trucks)} truck details")

    # 5. Driver Details
    if 'drivers_details' not in existing_tables:
        logger.info("Creating drivers_details table...")

        cursor.execute('''
            CREATE TABLE drivers_details (
                driver_id TEXT PRIMARY KEY,
                name TEXT,
                gender TEXT,
                age INTEGER,
                experience INTEGER,
                driving_style TEXT,
                ratings REAL,
                vehicle_no TEXT,
                average_speed_mph REAL
            )
        ''')

        drivers = []
        for i in range(1, 5001):  # Create 5k drivers
            experience = random.randint(1, 25)
            driving_style = np.random.choice(['Conservative', 'Normal', 'Aggressive'], p=[0.3, 0.5, 0.2])

            # Rating based on experience and style
            base_rating = 3.5 + (experience / 25) * 1.0
            style_bonus = {'Conservative': 0.3, 'Normal': 0.0, 'Aggressive': -0.3}
            rating = base_rating + style_bonus[driving_style] + np.random.normal(0, 0.3)
            rating = max(1.0, min(5.0, rating))

            drivers.append((
                f'D{i:05d}',
                f'Driver_{i}',
                np.random.choice(['M', 'F'], p=[0.7, 0.3]),
                random.randint(25, 65),  # age
                experience,
                driving_style,
                round(rating, 1),
                f'T{random.randint(1, 10000):05d}',  # vehicle_no
                round(random.uniform(40, 75), 1)  # average_speed
            ))

        cursor.executemany(
            'INSERT INTO drivers_details VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            drivers
        )
        logger.info(f"Inserted {len(drivers)} driver details")

    # 6. Traffic Details
    if 'traffic_details' not in existing_tables:
        logger.info("Creating traffic_details table...")

        cursor.execute('''
            CREATE TABLE traffic_details (
                route_id TEXT,
                date TEXT,
                hour INTEGER,
                no_of_vehicles INTEGER,
                accident INTEGER
            )
        ''')

        traffic = []
        routes = ['R001', 'R002', 'R003', 'R004', 'R005']
        base_date = datetime.now() - timedelta(days=180)

        for route in routes:
            for day in range(180):
                date = base_date + timedelta(days=day)
                for hour in range(24):
                    # Peak hours have more traffic
                    if hour in [7, 8, 17, 18, 19]:
                        base_vehicles = random.randint(200, 500)
                    elif hour in [9, 10, 11, 12, 13, 14, 15, 16]:
                        base_vehicles = random.randint(100, 300)
                    else:
                        base_vehicles = random.randint(20, 150)

                    accident = 1 if np.random.random() < 0.01 else 0  # 1% accident rate

                    traffic.append((
                        route,
                        date.strftime('%Y-%m-%d'),
                        hour,
                        base_vehicles,
                        accident
                    ))

        cursor.executemany(
            'INSERT INTO traffic_details VALUES (?, ?, ?, ?, ?)',
            traffic
        )
        logger.info(f"Inserted {len(traffic)} traffic records")

    # 7. City Weather
    if 'city_weather' not in existing_tables:
        logger.info("Creating city_weather table...")

        cursor.execute('''
            CREATE TABLE city_weather (
                city_id TEXT,
                date TEXT,
                hour INTEGER,
                temp REAL,
                wind_speed REAL,
                description TEXT,
                precip REAL,
                humidity REAL,
                visibility REAL,
                pressure REAL
            )
        ''')

        city_weather = []
        cities = ['NYC', 'BOS', 'WAS', 'PHI', 'CHI', 'DET', 'LA', 'SF']
        base_date = datetime.now() - timedelta(days=180)

        for city in cities:
            for day in range(180):
                date = base_date + timedelta(days=day)
                # Daily weather (simplified - same for all hours in a day)
                day_of_year = date.timetuple().tm_yday
                seasonal_temp = 20 + 15 * np.sin(2 * np.pi * day_of_year / 365)

                for hour in range(0, 24, 6):  # Every 6 hours
                    city_weather.append((
                        city,
                        date.strftime('%Y-%m-%d'),
                        hour,
                        round(seasonal_temp + np.random.normal(0, 5), 1),
                        round(np.random.gamma(2, 3), 1),
                        np.random.choice(['Clear', 'Cloudy', 'Rainy', 'Snowy'], p=[0.5, 0.3, 0.15, 0.05]),
                        round(np.random.exponential(2), 1),
                        round(np.random.normal(65, 15), 1),
                        round(15 - np.random.exponential(1), 1),
                        round(np.random.normal(30.0, 0.5), 2)
                    ))

        cursor.executemany(
            'INSERT INTO city_weather VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            city_weather
        )
        logger.info(f"Inserted {len(city_weather)} city weather records")

    connection.commit()
    logger.info("Comprehensive sample database created successfully with full pipeline data")
