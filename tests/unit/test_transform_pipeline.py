"""
Unit tests for pipeline.transform.transform_pipeline.

Run from ml_pipeline/ml_pipeline/:
    python -m pytest tests/unit/test_transform_pipeline.py -v
"""

import sys
import os

import numpy as np
import pandas as pd
import pytest

# Ensure the package root is on sys.path when running from repo root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from pipeline.transform import transform_pipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_data_dict():
    """Minimal but self-consistent data_dict (1 trip, matching IDs)."""
    departure = pd.Timestamp('2019-01-01 08:00:00', tz='UTC')
    arrival = pd.Timestamp('2019-01-01 14:00:00', tz='UTC')

    return {
        'routes_df': pd.DataFrame({
            'route_id': [1],
            'origin_id': ['CityA'],
            'destination_id': ['CityB'],
            'distance': [300.0],
            'average_hours': [6.0],
        }),
        'routes_weather': pd.DataFrame({
            'route_id': [1],
            'Date': ['2019-01-01'],
            'temp': [60.0],
            'wind_speed': [10.0],
            'description': ['Clear'],
            'precip': [0.0],
            'humidity': [50.0],
            'visibility': [10.0],
            'pressure': [30.0],
        }),
        'truck_df': pd.DataFrame({
            'truck_id': [101],
            'truck_age': [3],
            'load_capacity_pounds': [3000.0],
            'mileage_mpg': [15.0],
            'fuel_type': ['diesel'],
        }),
        'traffic_df': pd.DataFrame({
            'route_id': [1],
            'date': ['2019-01-01'],
            'hour': [800],
            'no_of_vehicles': [200],
            'accident': [0],
        }),
        'driver_df': pd.DataFrame({
            'driver_id': [1],
            'name': ['Alice'],
            'gender': ['female'],
            'age': [35],
            'experience': [10],
            'driving_style': ['proactive'],
            'ratings': [4.5],
            'vehicle_no': [101],
            'average_speed_mph': [60.0],
        }),
        'weather_df': pd.DataFrame({
            'city_id': ['CityA', 'CityB'],
            'date': ['2019-01-01', '2019-01-01'],
            'hour': [800, 1400],
            'temp': [58.0, 62.0],
            'wind_speed': [8.0, 12.0],
            'description': ['Clear', 'Cloudy'],
            'precip': [0.0, 0.1],
            'humidity': [45.0, 55.0],
            'visibility': [10.0, 9.0],
            'pressure': [30.1, 29.9],
        }),
        'schedule_df': pd.DataFrame({
            'truck_id': [101],
            'route_id': [1],
            'departure_date': [departure],
            'estimated_arrival': [arrival],
            'delay': [0],
        }),
    }


@pytest.fixture
def missing_gender_data_dict(minimal_data_dict):
    """data_dict where gender and driving_style contain NaN."""
    data = {key: df.copy() for key, df in minimal_data_dict.items()}
    data['driver_df']['gender'] = np.nan
    data['driver_df']['driving_style'] = np.nan
    return data


@pytest.fixture
def empty_schedule_data_dict(minimal_data_dict):
    """data_dict where schedule_df is empty."""
    data = {key: df.copy() for key, df in minimal_data_dict.items()}
    data['schedule_df'] = data['schedule_df'].iloc[0:0]
    return data


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTransformPipeline:
    """Unit tests for transform_pipeline."""

    def test_returns_dataframe(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        assert isinstance(result, pd.DataFrame)

    def test_output_has_rows(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        assert len(result) > 0

    def test_delay_column_preserved(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        assert 'delay' in result.columns

    def test_route_weather_features_present(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        route_weather_cols = [
            'route_avg_temp', 'route_avg_wind', 'route_avg_precip',
            'route_avg_humidity', 'route_avg_visibility', 'route_avg_pressure',
            'route_description',
        ]
        for col in route_weather_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_origin_dest_weather_features_present(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        od_cols = [
            'origin_avg_temp', 'origin_avg_wind', 'origin_avg_precip',
            'origin_avg_humidity', 'origin_avg_visibility', 'origin_avg_pressure',
            'dest_avg_temp', 'dest_avg_wind', 'dest_avg_precip',
            'dest_avg_humidity', 'dest_avg_visibility', 'dest_avg_pressure',
        ]
        for col in od_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_traffic_features_present(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        assert 'avg_nov' in result.columns
        assert 'accident' in result.columns

    def test_truck_features_present(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        truck_cols = ['truck_age', 'load_capacity_pounds', 'mileage_mpg', 'fuel_type']
        for col in truck_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_driver_features_present(self, minimal_data_dict):
        result = transform_pipeline(minimal_data_dict)
        driver_cols = ['age', 'experience', 'ratings', 'average_speed_mph', 'driving_style']
        for col in driver_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_missing_gender_filled_with_unknown(self, missing_gender_data_dict):
        result = transform_pipeline(missing_gender_data_dict)
        assert 'gender' in result.columns
        assert (result['gender'] == 'unknown').all()

    def test_missing_driving_style_filled_with_unknown(self, missing_gender_data_dict):
        result = transform_pipeline(missing_gender_data_dict)
        assert 'driving_style' in result.columns
        assert (result['driving_style'] == 'unknown').all()

    def test_empty_schedule_returns_empty_dataframe(self, empty_schedule_data_dict):
        result = transform_pipeline(empty_schedule_data_dict)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
