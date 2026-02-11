"""
Database configuration and connection utilities.

This module handles database connections for PostgreSQL and MySQL databases
used in the truck delay prediction ETL pipeline.
"""

import os
import sqlite3
from typing import Optional
import psycopg2
import pymysql
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class DatabaseConfig:
    """Database configuration class to manage connection parameters."""

    # PostgreSQL Configuration
    POSTGRES_HOST = os.getenv('POSTGRES_HOST', 'localhost')
    POSTGRES_PORT = int(os.getenv('POSTGRES_PORT', '5432'))
    POSTGRES_USER = os.getenv('POSTGRES_USER', '')
    POSTGRES_PASSWORD = os.getenv('POSTGRES_PASSWORD', '')
    POSTGRES_DB = os.getenv('POSTGRES_DB', 'TruckDelay')

    # MySQL Configuration
    MYSQL_HOST = os.getenv('MYSQL_HOST', '127.0.0.1')
    MYSQL_PORT = int(os.getenv('MYSQL_PORT', '3306'))
    MYSQL_USER = os.getenv('MYSQL_USER', '')
    MYSQL_PASSWORD = os.getenv('MYSQL_PASSWORD', '')
    MYSQL_DB = os.getenv('MYSQL_DB', 'truck_delay')

    # SQLite Configuration (fallback option)
    SQLITE_DB_PATH = os.getenv('SQLITE_DB_PATH', 'data/truck_delay.db')
    USE_SQLITE = os.getenv('USE_SQLITE', 'true').lower() == 'true'


def get_postgres_connection():
    """
    Establish a connection to the PostgreSQL database.

    Returns:
        psycopg2.connection: PostgreSQL database connection object

    Raises:
        psycopg2.Error: If connection fails
    """
    try:
        connection = psycopg2.connect(
            user=DatabaseConfig.POSTGRES_USER,
            password=DatabaseConfig.POSTGRES_PASSWORD,
            host=DatabaseConfig.POSTGRES_HOST,
            port=DatabaseConfig.POSTGRES_PORT,
            database=DatabaseConfig.POSTGRES_DB
        )
        return connection
    except psycopg2.Error as e:
        raise Exception(f"Failed to connect to PostgreSQL: {e}")


def get_mysql_connection():
    """
    Establish a connection to the MySQL database.

    Returns:
        pymysql.connection: MySQL database connection object

    Raises:
        pymysql.Error: If connection fails
    """
    try:
        connection = pymysql.connect(
            user=DatabaseConfig.MYSQL_USER,
            passwd=DatabaseConfig.MYSQL_PASSWORD,
            db=DatabaseConfig.MYSQL_DB,
            host=DatabaseConfig.MYSQL_HOST,
            port=DatabaseConfig.MYSQL_PORT
        )
        return connection
    except pymysql.Error as e:
        raise Exception(f"Failed to connect to MySQL: {e}")


def get_sqlite_connection():
    """
    Establish a connection to the SQLite database.

    Returns:
        sqlite3.connection: SQLite database connection object

    Raises:
        sqlite3.Error: If connection fails
    """
    try:
        # Create data directory if it doesn't exist
        db_path = DatabaseConfig.SQLITE_DB_PATH
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        connection = sqlite3.connect(db_path)
        # Enable row factory for dict-like access
        connection.row_factory = sqlite3.Row
        return connection
    except sqlite3.Error as e:
        raise Exception(f"Failed to connect to SQLite: {e}")


def get_db_connection():
    """
    Get database connection based on configuration.
    Defaults to SQLite if USE_SQLITE is True or if PostgreSQL fails.

    Returns:
        Database connection object
    """
    if DatabaseConfig.USE_SQLITE:
        return get_sqlite_connection()
    else:
        try:
            return get_postgres_connection()
        except Exception:
            # Fallback to SQLite if PostgreSQL fails
            return get_sqlite_connection()


def close_connection(connection: Optional[object]) -> None:
    """
    Safely close a database connection.

    Args:
        connection: Database connection object to close
    """
    if connection:
        try:
            connection.close()
        except Exception as e:
            print(f"Error closing connection: {e}")
