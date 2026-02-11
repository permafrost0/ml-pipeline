"""
ETL Pipeline execution script.

This script provides a command-line interface to run the ETL pipeline
with various configuration options.

Usage:
    python scripts/run_etl.py
    python scripts/run_etl.py --save-raw
    python scripts/run_etl.py --output data/my_output.parquet --format parquet
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.etl import run_etl_pipeline
from utils.logger import get_etl_logger

logger = get_etl_logger()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run the truck delay prediction ETL pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full ETL pipeline (extract, transform, load to local)
  python scripts/run_etl.py

  # Save raw extracted data as well
  python scripts/run_etl.py --save-raw

  # Custom output path and format
  python scripts/run_etl.py --output data/processed/final.parquet --format parquet
        """
    )

    parser.add_argument(
        '--save-raw',
        action='store_true',
        help='Save raw extracted data to data/raw/ directory'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='data/processed/truck_final.csv',
        help='Output file path for local storage (default: data/processed/truck_final.csv)'
    )

    parser.add_argument(
        '--format',
        type=str,
        choices=['csv', 'parquet', 'pickle'],
        default='csv',
        help='Output file format (default: csv)'
    )

    return parser.parse_args()


def main():
    """Main entry point for the ETL script."""
    args = parse_arguments()

    logger.info("ETL Pipeline Configuration:")
    logger.info(f"  Save raw data: {args.save_raw}")
    logger.info(f"  Output path: {args.output}")
    logger.info(f"  Output format: {args.format}")
    logger.info("")

    try:
        # Run ETL pipeline
        final_data = run_etl_pipeline(
            save_raw=args.save_raw,
            local_path=args.output,
            local_format=args.format
        )

        logger.info("\n" + "=" * 80)
        logger.info("SUCCESS!")
        logger.info("=" * 80)
        logger.info(f"Final dataset: {final_data.shape[0]} rows, {final_data.shape[1]} columns")
        logger.info(f"Saved to: {args.output}")

        return 0

    except Exception as e:
        logger.error("\n" + "=" * 80)
        logger.error("FAILURE!")
        logger.error("=" * 80)
        logger.error(f"ETL pipeline failed: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
