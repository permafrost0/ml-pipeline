"""
Prediction module for truck delay prediction.

This module provides functions to load trained models and make predictions
on new data.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, Optional, Dict, Union

from models.preprocessor import TruckDelayPreprocessor
from config.model_config import FeatureConfig
from utils.logger import setup_logger

logger = setup_logger(__name__)


def load_prediction_artifacts(
    artifacts_dir: str = 'artifacts'
) -> Tuple[object, TruckDelayPreprocessor]:
    """
    Load trained model and preprocessor from artifacts directory.

    Args:
        artifacts_dir: Directory containing saved artifacts

    Returns:
        Tuple[object, TruckDelayPreprocessor]: (model, preprocessor)
    """
    logger.info(f"Loading prediction artifacts from {artifacts_dir}")

    artifacts_path = Path(artifacts_dir)

    # Find model file (prioritize rfc, then any pkl file)
    model_files = list(artifacts_path.glob('truck_classification_rfc.pkl'))
    if not model_files:
        model_files = list(artifacts_path.glob('truck_classification_*.pkl'))

    if not model_files:
        raise FileNotFoundError(f"No model file found in {artifacts_dir}")

    model_path = model_files[0]
    logger.info(f"Loading model from {model_path}")

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # Load preprocessor
    preprocessor = TruckDelayPreprocessor()
    preprocessor.load_artifacts(artifacts_dir)

    logger.info("Artifacts loaded successfully")
    return model, preprocessor


def prepare_input_data(
    data: Union[pd.DataFrame, Dict],
    preprocessor: TruckDelayPreprocessor
) -> pd.DataFrame:
    """
    Prepare input data for prediction.

    Args:
        data: Input data (DataFrame or dict)
        preprocessor: Fitted preprocessor

    Returns:
        pd.DataFrame: Preprocessed data ready for prediction
    """
    # Convert dict to DataFrame if needed
    if isinstance(data, dict):
        data = pd.DataFrame([data])

    # Make a copy to avoid modifying original
    df = data.copy()

    # Ensure all required columns are present
    required_cols = preprocessor.num_cols + preprocessor.cat_cols

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Extract only the required columns
    df = df[required_cols]

    # Preprocess
    df_processed = preprocessor.transform(df)

    return df_processed


def predict_delay_probability(
    data: Union[pd.DataFrame, Dict],
    model: object = None,
    preprocessor: TruckDelayPreprocessor = None,
    artifacts_dir: str = 'artifacts'
) -> np.ndarray:
    """
    Predict delay probability for input data.

    Args:
        data: Input data (DataFrame or dict with feature values)
        model: Trained model (if None, will load from artifacts)
        preprocessor: Fitted preprocessor (if None, will load from artifacts)
        artifacts_dir: Directory containing artifacts (used if model/preprocessor not provided)

    Returns:
        np.ndarray: Array of delay probabilities (shape: [n_samples, 2])
                   Column 0: probability of no delay
                   Column 1: probability of delay
    """
    # Load artifacts if not provided
    if model is None or preprocessor is None:
        model, preprocessor = load_prediction_artifacts(artifacts_dir)

    # Prepare input data
    X = prepare_input_data(data, preprocessor)

    # Make prediction
    probabilities = model.predict_proba(X)

    return probabilities


def predict_delay_class(
    data: Union[pd.DataFrame, Dict],
    model: object = None,
    preprocessor: TruckDelayPreprocessor = None,
    artifacts_dir: str = 'artifacts',
    threshold: float = 0.5
) -> np.ndarray:
    """
    Predict delay class (0 or 1) for input data.

    Args:
        data: Input data
        model: Trained model
        preprocessor: Fitted preprocessor
        artifacts_dir: Directory containing artifacts
        threshold: Classification threshold (default: 0.5)

    Returns:
        np.ndarray: Array of predicted classes (0: no delay, 1: delay)
    """
    # Get probabilities
    probabilities = predict_delay_probability(data, model, preprocessor, artifacts_dir)

    # Apply threshold
    predictions = (probabilities[:, 1] >= threshold).astype(int)

    return predictions


def predict_batch(
    df: pd.DataFrame,
    model: object = None,
    preprocessor: TruckDelayPreprocessor = None,
    artifacts_dir: str = 'artifacts',
    include_probability: bool = True
) -> pd.DataFrame:
    """
    Make predictions for a batch of records.

    Args:
        df: DataFrame with input features
        model: Trained model
        preprocessor: Fitted preprocessor
        artifacts_dir: Directory containing artifacts
        include_probability: Whether to include probability columns

    Returns:
        pd.DataFrame: Original DataFrame with added prediction columns
    """
    logger.info(f"Making batch predictions for {len(df)} records...")

    # Load artifacts if needed
    if model is None or preprocessor is None:
        model, preprocessor = load_prediction_artifacts(artifacts_dir)

    # Make predictions
    probabilities = predict_delay_probability(df, model, preprocessor, artifacts_dir)
    predictions = (probabilities[:, 1] >= 0.5).astype(int)

    # Add to DataFrame
    result = df.copy()
    result['predicted_delay'] = predictions

    if include_probability:
        result['prob_no_delay'] = probabilities[:, 0]
        result['prob_delay'] = probabilities[:, 1]

    logger.info(f"Batch predictions complete. {predictions.sum()} delays predicted out of {len(df)}")

    return result


def create_prediction_input(
    route_weather: Dict[str, float],
    origin_weather: Dict[str, float],
    dest_weather: Dict[str, float],
    traffic: Dict[str, float],
    truck: Dict[str, float],
    driver: Dict[str, float]
) -> Dict[str, float]:
    """
    Create a prediction input dictionary from separate feature groups.

    This is a convenience function for creating properly formatted input
    for the Streamlit app or API.

    Args:
        route_weather: Route weather features
        origin_weather: Origin weather features
        dest_weather: Destination weather features
        traffic: Traffic features
        truck: Truck features
        driver: Driver features

    Returns:
        Dict[str, float]: Combined feature dictionary

    Example:
        >>> input_data = create_prediction_input(
        ...     route_weather={'route_avg_temp': 28.3, 'route_avg_wind': 4.3, ...},
        ...     origin_weather={'origin_avg_temp': 30.0, ...},
        ...     dest_weather={'dest_avg_temp': 31.2, ...},
        ...     traffic={'avg_nov': 1932.7, 'accident': 1},
        ...     truck={'truck_age': 10, 'load_capacity_pounds': 3000, ...},
        ...     driver={'age': 48, 'experience': 9, ...}
        ... )
    """
    input_dict = {}
    input_dict.update(route_weather)
    input_dict.update(origin_weather)
    input_dict.update(dest_weather)
    input_dict.update(traffic)
    input_dict.update(truck)
    input_dict.update(driver)

    return input_dict


def format_prediction_result(
    probability: float,
    threshold: float = 0.5
) -> Dict[str, Union[str, float]]:
    """
    Format prediction result for display.

    Args:
        probability: Delay probability (0-1)
        threshold: Classification threshold

    Returns:
        Dict with formatted results
    """
    prediction = "Delay Expected" if probability >= threshold else "On Time"
    confidence = probability if probability >= threshold else (1 - probability)

    return {
        'prediction': prediction,
        'delay_probability': probability,
        'delay_probability_percent': f"{probability * 100:.2f}%",
        'confidence': confidence,
        'confidence_percent': f"{confidence * 100:.2f}%"
    }
