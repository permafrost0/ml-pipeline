"""
CSV-based data extraction module for truck delay prediction ETL pipeline.

This module handles extraction of data from raw CSV files instead of databases.
"""

import pandas as pd
from typing import Dict
import warnings
from pathlib import Path

from utils.logger import setup_logger

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def load_raw_data(csv_path: str = 'data/raw/raw_data.csv') -> pd.DataFrame:
    """
    Load raw data from CSV file.

    Args:
        csv_path: Path to the raw data CSV file

    Returns:
        pd.DataFrame: Raw dataset
    """
    logger.info(f"Loading raw data from {csv_path}")

    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Raw data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded raw dataset with {len(df)} rows and {len(df.columns)} columns")

    return df


def extract_route_details(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract route details from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Routes details
    """
    logger.info("Extracting route details from raw data...")

    routes_df = raw_df[['route_id', 'origin_city', 'destination_city',
                       'distance_miles', 'estimated_duration_hours']].drop_duplicates()

    # Rename columns to match expected format
    routes_df = routes_df.rename(columns={
        'origin_city': 'origin_id',
        'destination_city': 'destination_id',
        'distance_miles': 'distance',
        'estimated_duration_hours': 'average_hours'
    })

    logger.info(f"Extracted {len(routes_df)} unique routes")
    return routes_df


def extract_route_weather(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract route weather data from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Route weather data
    """
    logger.info("Extracting route weather from raw data...")

    # Convert route weather columns
    weather_df = raw_df[[
        'route_id', 'departure_date',
        'route_avg_temperature_f', 'route_avg_wind_speed_mph',
        'route_weather_condition', 'route_avg_precipitation_inches',
        'route_avg_humidity_percent', 'route_avg_visibility_miles',
        'route_avg_pressure_inHg'
    ]].copy()

    # Rename columns to match expected format
    weather_df = weather_df.rename(columns={
        'departure_date': 'Date',
        'route_avg_temperature_f': 'temp',
        'route_avg_wind_speed_mph': 'wind_speed',
        'route_weather_condition': 'description',
        'route_avg_precipitation_inches': 'precip',
        'route_avg_humidity_percent': 'humidity',
        'route_avg_visibility_miles': 'visibility',
        'route_avg_pressure_inHg': 'pressure'
    })

    # Convert Date to date only (remove time)
    weather_df['Date'] = pd.to_datetime(weather_df['Date']).dt.date.astype(str)

    # Remove duplicates (same route, same date)
    weather_df = weather_df.drop_duplicates(['route_id', 'Date'])

    logger.info(f"Extracted {len(weather_df)} route weather records")
    return weather_df


def extract_truck_details(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract truck details from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Truck details
    """
    logger.info("Extracting truck details from raw data...")

    truck_df = raw_df[[
        'truck_id', 'truck_age_years', 'load_capacity_pounds',
        'fuel_efficiency_mpg', 'fuel_type'
    ]].drop_duplicates('truck_id')

    # Rename columns to match expected format
    truck_df = truck_df.rename(columns={
        'truck_age_years': 'truck_age',
        'fuel_efficiency_mpg': 'mileage_mpg'
    })

    logger.info(f"Extracted {len(truck_df)} unique trucks")
    return truck_df


def extract_driver_details(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract driver details from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Driver details
    """
    logger.info("Extracting driver details from raw data...")

    driver_df = raw_df[[
        'driver_id', 'driver_name', 'driver_gender', 'driver_age',
        'driver_experience_years', 'driving_style', 'driver_rating',
        'truck_id', 'average_speed_mph'
    ]].drop_duplicates('driver_id')

    # Rename columns to match expected format
    driver_df = driver_df.rename(columns={
        'driver_name': 'name',
        'driver_gender': 'gender',
        'driver_age': 'age',
        'driver_experience_years': 'experience',
        'driver_rating': 'ratings',
        'truck_id': 'vehicle_no'
    })

    logger.info(f"Extracted {len(driver_df)} unique drivers")
    return driver_df


def extract_traffic_details(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract traffic details from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Traffic details
    """
    logger.info("Extracting traffic details from raw data...")

    traffic_df = raw_df[[
        'route_id', 'departure_date', 'departure_hour',
        'traffic_density_vehicles_per_hour', 'accident_reported'
    ]].copy()

    # Rename columns to match expected format
    traffic_df = traffic_df.rename(columns={
        'departure_date': 'date',
        'departure_hour': 'hour',
        'traffic_density_vehicles_per_hour': 'no_of_vehicles',
        'accident_reported': 'accident'
    })

    # Convert date to date only
    traffic_df['date'] = pd.to_datetime(traffic_df['date']).dt.date.astype(str)

    logger.info(f"Extracted {len(traffic_df)} traffic records")
    return traffic_df


def extract_city_weather(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract city weather data from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: City weather data
    """
    logger.info("Extracting city weather from raw data...")

    # Departure city weather
    dep_weather = raw_df[[
        'origin_city', 'departure_date', 'departure_hour',
        'departure_temperature_f', 'departure_wind_speed_mph',
        'departure_weather_condition', 'departure_precipitation_inches',
        'departure_humidity_percent', 'departure_visibility_miles',
        'departure_pressure_inHg'
    ]].copy()

    dep_weather = dep_weather.rename(columns={
        'origin_city': 'city_id',
        'departure_date': 'date',
        'departure_hour': 'hour',
        'departure_temperature_f': 'temp',
        'departure_wind_speed_mph': 'wind_speed',
        'departure_weather_condition': 'description',
        'departure_precipitation_inches': 'precip',
        'departure_humidity_percent': 'humidity',
        'departure_visibility_miles': 'visibility',
        'departure_pressure_inHg': 'pressure'
    })

    # Arrival city weather
    arr_weather = raw_df[[
        'destination_city', 'departure_date', 'departure_hour',
        'arrival_temperature_f', 'arrival_wind_speed_mph',
        'arrival_weather_condition', 'arrival_precipitation_inches',
        'arrival_humidity_percent', 'arrival_visibility_miles',
        'arrival_pressure_inHg'
    ]].copy()

    arr_weather = arr_weather.rename(columns={
        'destination_city': 'city_id',
        'departure_date': 'date',
        'departure_hour': 'hour',
        'arrival_temperature_f': 'temp',
        'arrival_wind_speed_mph': 'wind_speed',
        'arrival_weather_condition': 'description',
        'arrival_precipitation_inches': 'precip',
        'arrival_humidity_percent': 'humidity',
        'arrival_visibility_miles': 'visibility',
        'arrival_pressure_inHg': 'pressure'
    })

    # Combine departure and arrival weather
    city_weather = pd.concat([dep_weather, arr_weather], ignore_index=True)

    # Convert date to date only
    city_weather['date'] = pd.to_datetime(city_weather['date']).dt.date.astype(str)

    # Remove duplicates
    city_weather = city_weather.drop_duplicates(['city_id', 'date', 'hour'])

    logger.info(f"Extracted {len(city_weather)} city weather records")
    return city_weather


def extract_schedule_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract truck schedule data from raw data.

    Args:
        raw_df: Raw DataFrame

    Returns:
        pd.DataFrame: Schedule data
    """
    logger.info("Extracting truck schedule data from raw data...")

    schedule_df = raw_df[[
        'truck_id', 'route_id', 'departure_date',
        'estimated_arrival', 'is_delayed'
    ]].copy()

    # Rename columns to match expected format
    schedule_df = schedule_df.rename(columns={
        'is_delayed': 'delay'
    })

    logger.info(f"Extracted {len(schedule_df)} schedule records")
    return schedule_df


def extract_all_data_from_csv(csv_path: str = 'data/raw/raw_data.csv') -> Dict[str, pd.DataFrame]:
    """
    Extract all data from CSV file.

    Args:
        csv_path: Path to raw data CSV

    Returns:
        Dict[str, pd.DataFrame]: Dictionary containing all extracted DataFrames
    """
    logger.info("Starting data extraction from CSV file...")

    # Load raw data
    raw_df = load_raw_data(csv_path)

    # Extract all tables
    data_dict = {
        'routes_df': extract_route_details(raw_df),
        'routes_weather': extract_route_weather(raw_df),
        'truck_df': extract_truck_details(raw_df),
        'traffic_df': extract_traffic_details(raw_df),
        'driver_df': extract_driver_details(raw_df),
        'weather_df': extract_city_weather(raw_df),
        'schedule_df': extract_schedule_data(raw_df)
    }

    logger.info("Data extraction from CSV completed successfully")
    logger.info(f"Total datasets extracted: {len(data_dict)}")

    for name, df in data_dict.items():
        logger.info(f"  - {name}: {len(df)} rows, {len(df.columns)} columns")

    return data_dict