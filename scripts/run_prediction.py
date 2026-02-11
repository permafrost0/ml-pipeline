#!/usr/bin/env python3
"""
ML Prediction Pipeline for Truck Delay Prediction

This script loads trained models and makes predictions on new data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from datetime import datetime, timedelta
import argparse
import warnings
warnings.filterwarnings('ignore')

# Setup logging
import sys
sys.path.append('.')
from utils.logger import setup_logger
from models.preprocessor import TruckDelayPreprocessor
from config.model_config import FeatureConfig

logger = setup_logger(__name__)


def load_model_and_preprocessor(
    model_path: str = 'artifacts/truck_classification_rfc.pkl',
    artifacts_dir: str = 'artifacts'
) -> tuple:
    """
    Load trained model and preprocessor.

    Args:
        model_path: Path to the trained model
        artifacts_dir: Directory containing encoder and scaler artifacts

    Returns:
        tuple: (model, preprocessor)
    """
    logger.info(f"Loading model from {model_path}")

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    logger.info(f"Loaded model: {type(model).__name__}")

    # Load preprocessor
    preprocessor = TruckDelayPreprocessor()
    preprocessor.load_artifacts(artifacts_dir)
    logger.info(f"Loaded preprocessor from {artifacts_dir}")

    return model, preprocessor


def generate_sample_prediction_data(n_samples: int = 100) -> pd.DataFrame:
    """
    Generate sample data for prediction demonstration matching ETL output format.

    Args:
        n_samples: Number of samples to generate

    Returns:
        pd.DataFrame: Sample data for prediction
    """
    logger.info(f"Generating {n_samples} samples for prediction...")

    np.random.seed(123)  # Different seed from training

    data = {}

    # Basic identifiers matching ETL output
    data['truck_id'] = [f'T{i+20000:05d}' for i in range(n_samples)]
    data['driver_id'] = [f'D{i+10000:05d}' for i in np.random.randint(1, 5000, n_samples)]
    data['name'] = [f'Driver_{i+20000}' for i in range(n_samples)]
    data['unique_id'] = [f'U{i+50000:05d}' for i in range(n_samples)]

    # Route information
    data['route_id'] = np.random.choice(['R001', 'R002', 'R003', 'R004', 'R005'], n_samples)
    route_origins = {'R001': 'NYC', 'R002': 'NYC', 'R003': 'BOS', 'R004': 'CHI', 'R005': 'LA'}
    route_dests = {'R001': 'BOS', 'R002': 'WAS', 'R003': 'PHI', 'R004': 'DET', 'R005': 'SF'}
    data['origin_id'] = [route_origins[r] for r in data['route_id']]
    data['destination_id'] = [route_dests[r] for r in data['route_id']]

    # Generate dates
    base_date = datetime.now() + timedelta(days=1)
    dates = [base_date + timedelta(days=i % 30) for i in range(n_samples)]
    data['departure_date'] = [d.strftime('%Y-%m-%d %H:%M:%S') for d in dates]

    # Route weather features
    data['route_avg_temp'] = np.round(np.random.normal(20, 10, n_samples), 1)
    data['route_avg_wind'] = np.round(np.random.gamma(2, 3, n_samples), 1)
    data['route_description'] = np.random.choice(['Clear', 'Cloudy', 'Rainy', 'Snowy', 'Foggy'], n_samples)
    data['route_avg_precip'] = np.round(np.random.exponential(2, n_samples), 1)
    data['route_avg_humidity'] = np.round(np.random.normal(60, 15, n_samples), 1)
    data['route_avg_visibility'] = np.round(np.random.normal(12, 3, n_samples), 1)
    data['route_avg_pressure'] = np.round(np.random.normal(30.0, 0.3, n_samples), 2)

    # Origin weather features
    data['origin_avg_temp'] = data['route_avg_temp'] + np.random.normal(0, 2, n_samples)
    data['origin_avg_wind'] = data['route_avg_wind'] + np.random.normal(0, 1, n_samples)
    data['origin_description'] = np.random.choice(['Clear', 'Cloudy', 'Rainy', 'Snowy', 'Foggy'], n_samples)
    data['origin_avg_precip'] = data['route_avg_precip'] + np.random.exponential(0.5, n_samples)
    data['origin_avg_humidity'] = data['route_avg_humidity'] + np.random.normal(0, 3, n_samples)
    data['origin_avg_visibility'] = data['route_avg_visibility'] + np.random.normal(0, 1, n_samples)
    data['origin_avg_pressure'] = data['route_avg_pressure'] + np.random.normal(0, 0.1, n_samples)

    # Destination weather features
    data['dest_avg_temp'] = data['route_avg_temp'] + np.random.normal(0, 2, n_samples)
    data['dest_avg_wind'] = data['route_avg_wind'] + np.random.normal(0, 1, n_samples)
    data['dest_description'] = np.random.choice(['Clear', 'Cloudy', 'Rainy', 'Snowy', 'Foggy'], n_samples)
    data['dest_avg_precip'] = data['route_avg_precip'] + np.random.exponential(0.5, n_samples)
    data['dest_avg_humidity'] = data['route_avg_humidity'] + np.random.normal(0, 3, n_samples)
    data['dest_avg_visibility'] = data['route_avg_visibility'] + np.random.normal(0, 1, n_samples)
    data['dest_avg_pressure'] = data['route_avg_pressure'] + np.random.normal(0, 0.1, n_samples)

    # Traffic features
    data['avg_nov'] = np.round(np.random.normal(150, 50, n_samples), 1)
    data['accident'] = np.random.choice([0, 1], n_samples, p=[0.99, 0.01])

    # Truck characteristics
    data['truck_age'] = np.random.randint(1, 16, n_samples)
    data['load_capacity_pounds'] = np.random.randint(20000, 80001, n_samples)
    data['mileage_mpg'] = np.round(np.random.uniform(4.0, 12.0, n_samples), 1)
    data['fuel_type'] = np.random.choice(['Diesel', 'Hybrid', 'Electric'], n_samples, p=[0.75, 0.20, 0.05])

    # Driver characteristics
    data['gender'] = np.random.choice(['M', 'F'], n_samples, p=[0.7, 0.3])
    data['age'] = np.random.randint(25, 66, n_samples)
    data['experience'] = np.random.randint(1, 26, n_samples)
    data['driving_style'] = np.random.choice(['Conservative', 'Normal', 'Aggressive'], n_samples, p=[0.3, 0.5, 0.2])
    data['ratings'] = np.round(np.random.uniform(1.0, 5.0, n_samples), 1)
    data['average_speed_mph'] = np.round(np.random.uniform(40, 75, n_samples), 1)

    # Clip values to realistic ranges
    for col in ['route_avg_temp', 'origin_avg_temp', 'dest_avg_temp']:
        data[col] = np.clip(data[col], -10, 45).round(1)

    for col in ['route_avg_wind', 'origin_avg_wind', 'dest_avg_wind']:
        data[col] = np.clip(data[col], 0, 35).round(1)

    for col in ['route_avg_precip', 'origin_avg_precip', 'dest_avg_precip']:
        data[col] = np.clip(data[col], 0, 25).round(1)

    for col in ['route_avg_humidity', 'origin_avg_humidity', 'dest_avg_humidity']:
        data[col] = np.clip(data[col], 20, 95).round(1)

    for col in ['route_avg_visibility', 'origin_avg_visibility', 'dest_avg_visibility']:
        data[col] = np.clip(data[col], 2, 20).round(1)

    for col in ['route_avg_pressure', 'origin_avg_pressure', 'dest_avg_pressure']:
        data[col] = np.clip(data[col], 28.5, 31.5).round(2)

    data['avg_nov'] = np.clip(data['avg_nov'], 20, 500).round(1)

    df = pd.DataFrame(data)
    logger.info(f"Generated prediction dataset with {len(df)} rows and {len(df.columns)} columns")

    return df


def preprocess_prediction_data(df: pd.DataFrame, preprocessor: TruckDelayPreprocessor) -> pd.DataFrame:
    """
    Preprocess prediction data using the same transformations as training.

    Args:
        df: Input DataFrame
        preprocessor: Fitted TruckDelayPreprocessor instance

    Returns:
        pd.DataFrame: Preprocessed feature matrix
    """
    logger.info("Preprocessing prediction data...")

    # Drop target and unnecessary columns
    X = df.drop(columns=[FeatureConfig.TARGET] + FeatureConfig.DROP_COLS, errors='ignore')

    logger.info(f"Input shape: {X.shape}")

    # Use preprocessor's transform method (handles missing values, scaling, encoding)
    X_processed = preprocessor.transform(X)

    logger.info(f"Preprocessed {X_processed.shape[0]} samples with {X_processed.shape[1]} features")

    return X_processed


def make_predictions(model, X: pd.DataFrame) -> dict:
    """
    Make predictions using the trained model.

    Args:
        model: Trained model
        X: Preprocessed feature DataFrame

    Returns:
        dict: Predictions and probabilities
    """
    logger.info(f"Making predictions with {type(model).__name__} model...")

    # Get predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]  # Probability of delay

    # Calculate summary statistics
    delay_count = np.sum(predictions)
    delay_rate = delay_count / len(predictions)
    avg_delay_prob = np.mean(probabilities)

    logger.info(f"Prediction Summary:")
    logger.info(f"  Total samples: {len(predictions)}")
    logger.info(f"  Predicted delays: {delay_count} ({delay_rate:.1%})")
    logger.info(f"  Average delay probability: {avg_delay_prob:.3f}")

    return {
        'predictions': predictions,
        'probabilities': probabilities,
        'delay_count': int(delay_count),
        'delay_rate': delay_rate,
        'avg_probability': avg_delay_prob
    }


def save_predictions(df: pd.DataFrame, results: dict, output_path: str = 'data/predictions') -> str:
    """
    Save predictions to CSV file.

    Args:
        df: Original DataFrame with input data
        results: Prediction results
        output_path: Output directory path

    Returns:
        str: Path to saved file
    """
    logger.info(f"Saving predictions to {output_path}")

    # Create output directory
    Path(output_path).mkdir(parents=True, exist_ok=True)

    # Add predictions to DataFrame
    output_df = df.copy()
    output_df['predicted_delay'] = results['predictions']
    output_df['delay_probability'] = results['probabilities']

    # Generate timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = Path(output_path) / f'truck_delay_predictions_{timestamp}.csv'

    # Save to CSV
    output_df.to_csv(filename, index=False)
    logger.info(f"Saved {len(output_df)} predictions to {filename}")

    # Create latest predictions symlink
    latest_filename = Path(output_path) / 'latest_predictions.csv'
    try:
        if latest_filename.exists():
            latest_filename.unlink()
        latest_filename.symlink_to(filename.name)
        logger.info("Created latest predictions symlink")
    except OSError:
        # Fallback for systems that don't support symlinks
        output_df.to_csv(latest_filename, index=False)
        logger.info("Created latest predictions copy")

    return str(filename)


def main():
    """Main prediction pipeline."""
    parser = argparse.ArgumentParser(
        description='Truck Delay Prediction Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Make predictions on new data
  python scripts/run_prediction.py --input data/new_data.csv

  # Generate sample predictions
  python scripts/run_prediction.py --samples 50

  # Use custom model
  python scripts/run_prediction.py --model artifacts/truck_classification_logistic.pkl
        """
    )
    parser.add_argument('--input', '-i',
                       help='Input CSV file with data to predict (if not provided, generates sample data)')
    parser.add_argument('--output', '-o', default='data/predictions',
                       help='Output directory for predictions (default: data/predictions)')
    parser.add_argument('--model', '-m', default='artifacts/truck_classification_rfc.pkl',
                       help='Path to trained model (default: artifacts/truck_classification_rfc.pkl)')
    parser.add_argument('--artifacts-dir', default='artifacts',
                       help='Directory containing preprocessor artifacts (default: artifacts)')
    parser.add_argument('--samples', '-n', type=int, default=100,
                       help='Number of sample predictions to generate (default: 100)')

    args = parser.parse_args()

    logger.info("Starting ML Prediction Pipeline")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Artifacts directory: {args.artifacts_dir}")
    logger.info("=" * 80)

    try:
        # 1. Load model and preprocessor
        model, preprocessor = load_model_and_preprocessor(args.model, args.artifacts_dir)

        # 2. Load or generate prediction data
        if args.input:
            logger.info(f"Loading input data from {args.input}")
            df = pd.read_csv(args.input)
            logger.info(f"Loaded {len(df)} samples from input file")
        else:
            logger.info("No input file provided, generating sample data...")
            df = generate_sample_prediction_data(args.samples)

        # 3. Preprocess data
        X = preprocess_prediction_data(df, preprocessor)

        # 4. Make predictions
        results = make_predictions(model, X)

        # 5. Save predictions
        output_file = save_predictions(df, results, args.output)

        # 6. Summary
        logger.info("=" * 80)
        logger.info("PREDICTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"Processed: {len(df)} samples")
        logger.info(f"Predicted delays: {results['delay_count']} ({results['delay_rate']:.1%})")
        logger.info(f"Saved to: {output_file}")

        # Show sample predictions
        sample_df = pd.read_csv(output_file)
        logger.info(f"\nSample predictions (first 10 rows):")
        display_cols = ['truck_id', 'route_id', 'departure_date', 'predicted_delay', 'delay_probability']
        logger.info(f"\n{sample_df[display_cols].head(10).to_string(index=False)}")

        return True

    except Exception as e:
        logger.error(f"Prediction pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)