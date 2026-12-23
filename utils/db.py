"""SQLite access. Connections are short lived so Dash worker threads never share one."""
import sqlite3
from contextlib import contextmanager

import pandas as pd

import config

SCHEMA = """
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    country_of_residence TEXT NOT NULL,
    account_age_days INTEGER NOT NULL,
    account_type TEXT NOT NULL
);
CREATE TABLE transactions (
    transaction_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    timestamp TEXT NOT NULL,
    amount REAL NOT NULL,
    merchant_category TEXT NOT NULL,
    country TEXT NOT NULL,
    device_id TEXT NOT NULL,
    ip_address TEXT NOT NULL,
    is_fraud INTEGER NOT NULL,          -- synthetic ground truth, never edited
    split TEXT NOT NULL,                -- train / validation / test, by time
    ml_score REAL,
    rule_score REAL,
    final_risk_score REAL,
    reviewed INTEGER NOT NULL DEFAULT 0,
    analyst_verdict TEXT,
    review_notes TEXT
);
CREATE INDEX idx_tx_user ON transactions(user_id);
CREATE INDEX idx_tx_risk ON transactions(final_risk_score);
CREATE TABLE features (
    transaction_id TEXT PRIMARY KEY REFERENCES transactions(transaction_id),
    amount REAL, amount_vs_user_avg REAL, hour INTEGER, is_foreign INTEGER,
    is_new_device INTEGER, is_public_ip INTEGER, is_new_category INTEGER,
    tx_last_hour INTEGER, countries_last_24h INTEGER, account_age_days INTEGER,
    merchant_category TEXT
);
CREATE TABLE rules (
    rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    conditions TEXT NOT NULL,           -- JSON, see rules/rules_engine.py
    risk_weight REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'analyst',
    created_at TEXT NOT NULL
);
CREATE TABLE rule_hits (
    transaction_id TEXT NOT NULL,
    rule_id INTEGER NOT NULL,
    PRIMARY KEY (transaction_id, rule_id)
);
CREATE TABLE alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL UNIQUE,  -- one alert per transaction, however often we rescore
    risk_score REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    resolution TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@contextmanager
def connect():
    """Open a connection, commit on success, roll back on error, always close."""
    path = config.db_path()
    if not path.exists():
        raise FileNotFoundError(f"No database at {path}. Build it with: python run.py --rebuild")
    conn = sqlite3.connect(path, timeout=10)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def query_df(sql, params=None) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_meta(key):
    with connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
