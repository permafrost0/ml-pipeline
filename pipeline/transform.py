"""
Data transformation and feature engineering module.

This module handles all data cleaning, feature engineering, and merging
operations from the ETL pipeline.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings

from utils.logger import setup_logger
from utils.helpers import convert_hour_to_time, create_custom_date

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


def clean_weather_data(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean weather data by converting hour format and creating custom_date.

    Args:
        weather_df: Raw weather DataFrame from MySQL

    Returns:
        pd.DataFrame: Cleaned weather DataFrame with custom_date column
    """
    logger.info("Cleaning weather data...")

    df = weather_df.copy()

    # Drop unnecessary columns
    columns_to_drop = ['chanceofrain', 'chanceoffog', 'chanceofsnow', 'chanceofthunder']
    df.drop(columns=[col for col in columns_to_drop if col in df.columns], inplace=True)

    # Convert hour to 4-digit string format then to time
    df['hour'] = df['hour'].apply(lambda x: f'{x:04d}')
    df['hour'] = pd.to_datetime(df['hour'], format='%H%M').dt.time

    # Create custom_date by combining date and hour
    custom_date = pd.to_datetime(df['date'].astype('str') + ' ' + df['hour'].astype('str'))
    df.insert(loc=1, column='custom_date', value=custom_date)

    logger.info(f"Cleaned weather data: {len(df)} rows")
    return df


def clean_routes_weather(routes_weather: pd.DataFrame) -> pd.DataFrame:
    """
    Clean routes weather data by dropping unnecessary columns.

    Args:
        routes_weather: Raw routes weather DataFrame from PostgreSQL

    Returns:
        pd.DataFrame: Cleaned routes weather DataFrame
    """
    logger.info("Cleaning routes weather data...")

    df = routes_weather.copy()

    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Drop unnecessary columns
    columns_to_drop = ['chanceofrain', 'chanceoffog', 'chanceofsnow', 'chanceofthunder']
    df.drop(columns=[col for col in columns_to_drop if col in df.columns], inplace=True)

    logger.info(f"Cleaned routes weather data: {len(df)} rows")
    return df


def clean_traffic_data(traffic_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean traffic data by converting hour format and creating custom_date.

    Args:
        traffic_df: Raw traffic DataFrame from MySQL

    Returns:
        pd.DataFrame: Cleaned traffic DataFrame with custom_date column
    """
    logger.info("Cleaning traffic data...")

    df = traffic_df.copy()

    # Convert hour to time format
    df['hour'] = df['hour'].apply(lambda x: f'{x:04d}')
    df['hour'] = pd.to_datetime(df['hour'], format='%H%M').dt.time

    # Create custom_date
    custom_date = pd.to_datetime(df['date'].astype('str') + ' ' + df['hour'].astype('str'))
    df.insert(1, 'custom_date', custom_date)

    logger.info(f"Cleaned traffic data: {len(df)} rows")
    return df


def create_route_weather_features(
    schedule_df: pd.DataFrame,
    routes_weather: pd.DataFrame
) -> pd.DataFrame:
    """
    Create aggregated route weather features using 6-hour intervals.

    Args:
        schedule_df: Schedule DataFrame
        routes_weather: Routes weather DataFrame

    Returns:
        pd.DataFrame: Schedule data merged with aggregated route weather features
    """
    logger.info("Creating route weather features (6-hour intervals)...")

    # Check if schedule_df is empty
    if schedule_df.empty:
        logger.info("Schedule DataFrame is empty - returning empty DataFrame with weather columns")
        weather_columns = ['temp_mean', 'temp_std', 'wind_speed_mean', 'wind_speed_std',
                          'precip_sum', 'humidity_mean', 'visibility_mean', 'pressure_mean']
        empty_df = schedule_df.copy()
        for col in weather_columns:
            empty_df[col] = pd.Series(dtype=float)
        return empty_df

    # Add unique_id to schedule
    schedule_copy = schedule_df.copy()
    schedule_copy.insert(0, 'unique_id', np.arange(len(schedule_copy)))

    # Convert date columns to datetime if needed
    schedule_copy['departure_date'] = pd.to_datetime(schedule_copy['departure_date'])
    schedule_copy['estimated_arrival'] = pd.to_datetime(schedule_copy['estimated_arrival'])

    # Create copy for 6-hour rounding
    schedule_6h = schedule_copy.copy()
    schedule_6h['departure_date'] = schedule_6h['departure_date'].dt.floor('6H')
    schedule_6h['estimated_arrival'] = schedule_6h['estimated_arrival'].dt.ceil('6H')

    # Create date ranges for each trip (6-hour intervals)
    date_ranges = [
        pd.date_range(start, end, freq='6H')
        for start, end in zip(schedule_6h['departure_date'], schedule_6h['estimated_arrival'])
    ]
    schedule_6h['Date'] = date_ranges

    # Explode date ranges
    schedule_exploded = schedule_6h.explode('Date', ignore_index=False)

    # Merge with routes weather
    schedule_weather = schedule_exploded.merge(
        routes_weather,
        on=['Date', 'route_id'],
        how='left'
    )

    # Aggregate weather features by trip
    schedule_weather_agg = schedule_weather.groupby(
        by=['unique_id', 'truck_id', 'route_id']
    ).agg(
        route_avg_temp=('temp', 'mean'),
        route_avg_wind=('wind_speed', 'mean'),
        route_description=('description', lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None),
        route_avg_precip=('precip', 'mean'),
        route_avg_humidity=('humidity', 'mean'),
        route_avg_visibility=('visibility', 'mean'),
        route_avg_pressure=('pressure', 'mean')
    )

    # Merge back with original schedule
    result = schedule_copy.merge(
        schedule_weather_agg,
        on=['unique_id', 'truck_id', 'route_id'],
        how='left'
    )

    logger.info(f"Created route weather features for {len(result)} records")
    return result


def create_origin_destination_weather_features(
    schedule_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    weather_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create aggregated origin and destination weather features using 1-hour intervals.

    Args:
        schedule_df: Schedule DataFrame with route_id
        routes_df: Routes DataFrame with origin_id and destination_id
        weather_df: City weather DataFrame

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (origin_weather_agg, dest_weather_agg)
    """
    logger.info("Creating origin and destination weather features (1-hour intervals)...")

    # Check if DataFrames are empty
    if schedule_df.empty or weather_df.empty:
        logger.info("Schedule or weather DataFrame is empty - returning empty DataFrames")
        weather_columns = ['temp_mean', 'temp_std', 'wind_speed_mean', 'wind_speed_std',
                          'precip_sum', 'humidity_mean', 'visibility_mean', 'pressure_mean']

        # Create empty aggregated DataFrames with proper structure
        empty_origin = pd.DataFrame(columns=['route_id'] + [f'origin_{col}' for col in weather_columns])
        empty_dest = pd.DataFrame(columns=['route_id'] + [f'dest_{col}' for col in weather_columns])

        return empty_origin, empty_dest

    # Merge schedule with routes to get origin and destination
    schedule_copy = schedule_df.copy()
    schedule_copy['departure_date'] = pd.to_datetime(schedule_copy['departure_date']).dt.round('1h')
    schedule_copy['estimated_arrival'] = pd.to_datetime(schedule_copy['estimated_arrival']).dt.round('1h')

    # Create hourly date ranges
    date_ranges = [
        pd.date_range(start, stop, freq='1h')
        for start, stop in zip(schedule_copy['departure_date'], schedule_copy['estimated_arrival'])
    ]
    schedule_copy['date'] = date_ranges
    schedule_exploded = schedule_copy.explode('date')

    # Merge with routes to get origin and destination IDs
    schedule_routes = schedule_exploded.merge(routes_df, on='route_id', how='left')

    # Create origin weather features
    logger.info("Aggregating origin weather features...")
    origin_weather = schedule_routes.merge(
        weather_df,
        left_on=['origin_id', 'date'],
        right_on=['city_id', 'custom_date'],
        how='left'
    )

    origin_weather_agg = origin_weather.groupby(
        by=['route_id', 'origin_id'],
        as_index=False
    ).agg(
        origin_avg_temp=('temp', 'mean'),
        origin_avg_wind=('wind_speed', 'mean'),
        origin_description=('description', lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None),
        origin_avg_precip=('precip', 'mean'),
        origin_avg_humidity=('humidity', 'mean'),
        origin_avg_visibility=('visibility', 'mean'),
        origin_avg_pressure=('pressure', 'mean')
    )

    # Create destination weather features
    logger.info("Aggregating destination weather features...")
    dest_weather = schedule_routes.merge(
        weather_df,
        left_on=['destination_id', 'date'],
        right_on=['city_id', 'custom_date'],
        how='left'
    )

    dest_weather_agg = dest_weather.groupby(
        by=['route_id', 'destination_id'],
        as_index=False
    ).agg(
        dest_avg_temp=('temp', 'mean'),
        dest_avg_wind=('wind_speed', 'mean'),
        dest_description=('description', lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None),
        dest_avg_precip=('precip', 'mean'),
        dest_avg_humidity=('humidity', 'mean'),
        dest_avg_visibility=('visibility', 'mean'),
        dest_avg_pressure=('pressure', 'mean')
    )

    logger.info(f"Created origin weather features for {len(origin_weather_agg)} route-origin pairs")
    logger.info(f"Created destination weather features for {len(dest_weather_agg)} route-destination pairs")

    return origin_weather_agg, dest_weather_agg


def create_traffic_features(
    schedule_df: pd.DataFrame,
    traffic_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Create aggregated traffic features using 1-hour intervals.

    Args:
        schedule_df: Schedule DataFrame
        traffic_df: Traffic DataFrame

    Returns:
        pd.DataFrame: Aggregated traffic features by route
    """
    logger.info("Creating traffic features (1-hour intervals)...")

    # Check if DataFrames are empty
    if schedule_df.empty or traffic_df.empty:
        logger.info("Schedule or traffic DataFrame is empty - returning empty DataFrame")
        traffic_columns = ['no_of_vehicles_mean', 'no_of_vehicles_std', 'accident_rate']
        empty_df = pd.DataFrame(columns=['route_id'] + traffic_columns)
        return empty_df

    # Prepare schedule with hourly intervals
    schedule_copy = schedule_df.copy()
    schedule_copy['departure_date'] = pd.to_datetime(schedule_copy['departure_date']).dt.round('1h')
    schedule_copy['estimated_arrival'] = pd.to_datetime(schedule_copy['estimated_arrival']).dt.round('1h')

    # Create date ranges
    date_ranges = [
        pd.date_range(start, stop, freq='1h')
        for start, stop in zip(schedule_copy['departure_date'], schedule_copy['estimated_arrival'])
    ]
    schedule_copy['custom_date'] = date_ranges
    schedule_exploded = schedule_copy.explode('custom_date')

    # Merge with traffic data
    schedule_traffic = schedule_exploded.merge(
        traffic_df,
        on=['route_id', 'custom_date'],
        how='left'
    )

    # Aggregate traffic features
    traffic_agg = schedule_traffic.groupby(by='route_id', as_index=False).agg(
        avg_nov=('no_of_vehicles', 'mean'),
        accident=('accident', lambda x: 1 if any(x == 1) else 0)
    )

    logger.info(f"Created traffic features for {len(traffic_agg)} routes")
    return traffic_agg


def merge_all_features(
    schedule_weather: pd.DataFrame,
    origin_weather: pd.DataFrame,
    dest_weather: pd.DataFrame,
    traffic_features: pd.DataFrame,
    truck_df: pd.DataFrame,
    driver_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge all features into final dataset.

    Args:
        schedule_weather: Schedule with route weather features
        origin_weather: Origin weather features
        dest_weather: Destination weather features
        traffic_features: Traffic features
        truck_df: Truck details
        driver_df: Driver details

    Returns:
        pd.DataFrame: Final merged dataset with all features
    """
    logger.info("Merging all features into final dataset...")

    # Start with schedule_weather
    final_df = schedule_weather.copy()

    # Merge origin weather
    final_df = final_df.merge(origin_weather, on='route_id', how='left')

    # Merge destination weather
    final_df = final_df.merge(dest_weather, on='route_id', how='left')

    # Merge traffic features
    final_df = final_df.merge(traffic_features, on='route_id', how='left')

    # Merge truck details
    final_df = final_df.merge(truck_df, on='truck_id', how='left')

    # Merge driver details (vehicle_no matches truck_id)
    final_df = final_df.merge(
        driver_df,
        left_on='truck_id',
        right_on='vehicle_no',
        how='left'
    ).drop(columns=['vehicle_no'])

    # Fill missing categorical values with 'unknown'
    final_df['gender'].fillna('unknown', inplace=True)
    final_df['driving_style'].fillna('unknown', inplace=True)

    logger.info(f"Final dataset created with {len(final_df)} rows and {len(final_df.columns)} columns")
    logger.info(f"Missing values: {final_df.isnull().sum().sum()} total")

    return final_df


def transform_pipeline(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Execute the complete transformation pipeline.

    Args:
        data_dict: Dictionary containing all extracted DataFrames with keys:
            - routes_df, routes_weather, truck_df, traffic_df,
              driver_df, weather_df, schedule_df

    Returns:
        pd.DataFrame: Final transformed dataset ready for modeling
    """
    logger.info("=" * 80)
    logger.info("Starting transformation pipeline")
    logger.info("=" * 80)

    # Extract individual DataFrames
    routes_df = data_dict['routes_df']
    routes_weather = data_dict['routes_weather']
    truck_df = data_dict['truck_df']
    traffic_df = data_dict['traffic_df']
    driver_df = data_dict['driver_df']
    weather_df = data_dict['weather_df']
    schedule_df = data_dict['schedule_df']

    # Step 1: Clean data
    weather_df = clean_weather_data(weather_df)
    routes_weather = clean_routes_weather(routes_weather)
    traffic_df = clean_traffic_data(traffic_df)

    # Step 2: Create route weather features
    schedule_weather = create_route_weather_features(schedule_df, routes_weather)

    # Step 3: Create origin and destination weather features
    origin_weather, dest_weather = create_origin_destination_weather_features(
        schedule_weather,
        routes_df,
        weather_df
    )

    # Step 4: Create traffic features
    traffic_features = create_traffic_features(schedule_weather, traffic_df)

    # Step 5: Merge all features
    final_df = merge_all_features(
        schedule_weather,
        origin_weather,
        dest_weather,
        traffic_features,
        truck_df,
        driver_df
    )

    logger.info("=" * 80)
    logger.info("Transformation pipeline completed successfully")
    logger.info("=" * 80)

    return final_df
