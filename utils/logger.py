"""
Logging configuration for the truck delay prediction pipeline.

This module provides a centralized logging setup for all components
of the ML pipeline (ETL, training, prediction).
"""

import logging
import os
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str,
    log_file: str = None,
    level: int = logging.INFO,
    console_output: bool = True
) -> logging.Logger:
    """
    Setup a logger with file and console handlers.

    Args:
        name: Logger name (usually __name__ of the calling module)
        log_file: Path to log file. If None, uses default location
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        console_output: Whether to output logs to console

    Returns:
        logging.Logger: Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Add console handler if requested
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # Add file handler if log_file is provided
    if log_file:
        # Create logs directory if it doesn't exist
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_default_log_path(component: str) -> str:
    """
    Get default log file path for a pipeline component.

    Args:
        component: Component name (e.g., 'etl', 'training', 'prediction')

    Returns:
        str: Path to log file
    """
    # Get project root directory
    project_root = Path(__file__).parent.parent

    # Create logs directory
    logs_dir = project_root / 'logs'
    logs_dir.mkdir(exist_ok=True)

    # Generate log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'{component}_{timestamp}.log'

    return str(logs_dir / log_filename)


# Pre-configured loggers for different components
def get_etl_logger(console_output: bool = True) -> logging.Logger:
    """Get logger for ETL pipeline."""
    return setup_logger(
        'etl',
        log_file=get_default_log_path('etl'),
        console_output=console_output
    )


def get_training_logger(console_output: bool = True) -> logging.Logger:
    """Get logger for model training."""
    return setup_logger(
        'training',
        log_file=get_default_log_path('training'),
        console_output=console_output
    )


def get_prediction_logger(console_output: bool = True) -> logging.Logger:
    """Get logger for prediction."""
    return setup_logger(
        'prediction',
        log_file=get_default_log_path('prediction'),
        console_output=console_output
    )
