import sqlite3
import os
import logging

logger = logging.getLogger(__name__)

DB_PATH = "marketmind_cache.db"

def init_db():
    """
    Initializes the SQLite database and creates the pipeline_history table if it doesn't exist.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                stock TEXT NOT NULL,
                period TEXT NOT NULL,
                regime TEXT NOT NULL,
                confidence REAL NOT NULL,
                strategy TEXT NOT NULL,
                position_size REAL NOT NULL,
                stop_loss REAL NOT NULL,
                annual_return REAL,
                sharpe_ratio REAL,
                benchmark_return REAL
            )
        """)
        conn.commit()
        conn.close()
        logger.info("SQLite Database initialized successfully.")
    except Exception as e:
        logger.exception("Failed to initialize SQLite Database.")

def save_run(stock: str, period: str, regime: str, confidence: float, strategy: str, 
             position_size: float, stop_loss: float, annual_return: float, 
             sharpe_ratio: float, benchmark_return: float):
    """
    Saves a completed pipeline run to the database history.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO pipeline_history (
                stock, period, regime, confidence, strategy, 
                position_size, stop_loss, annual_return, sharpe_ratio, benchmark_return
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (stock, period, regime, confidence, strategy, position_size, stop_loss, annual_return, sharpe_ratio, benchmark_return))
        conn.commit()
        conn.close()
        logger.info(f"Successfully cached run history for {stock}.")
    except Exception as e:
        logger.exception(f"Error saving run history to database for {stock}")

def get_history(limit: int = 10) -> list:
    """
    Retrieves the most recent completed pipeline runs.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT timestamp, stock, period, regime, confidence, strategy, 
                   position_size, stop_loss, annual_return, sharpe_ratio, benchmark_return
            FROM pipeline_history
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        history = []
        for r in rows:
            history.append({
                "timestamp": r[0],
                "stock": r[1],
                "period": r[2],
                "regime": r[3],
                "confidence": r[4],
                "strategy": r[5],
                "position_size": r[6],
                "stop_loss": r[7],
                "annual_return": r[8],
                "sharpe_ratio": r[9],
                "benchmark_return": r[10]
            })
        return history
    except Exception as e:
        logger.exception("Error fetching pipeline history from database")
        return []
