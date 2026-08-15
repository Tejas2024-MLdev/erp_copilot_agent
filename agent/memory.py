"""
Structured memory: a simple SQLite log of past agent decisions.

Deliberately structured (not a vector DB) - for this use case the agent needs
exact recall of "what did we decide for SKU-X last time and what happened",
not semantic similarity search. Using a vector DB here would be over-engineering
for the sake of a buzzword; a plain table is the honest choice.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "memory.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            sku TEXT,
            user_query TEXT,
            recommended_action TEXT,
            confidence TEXT,
            critic_verdict TEXT,
            full_answer_json TEXT
        )
    """)
    return conn


def log_decision(user_query: str, final_answer: dict):
    conn = _connect()
    conn.execute(
        "INSERT INTO decisions (timestamp, sku, user_query, recommended_action, confidence, critic_verdict, full_answer_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            datetime.utcnow().isoformat(),
            final_answer.get("sku"),
            user_query,
            final_answer.get("recommended_action"),
            final_answer.get("confidence"),
            final_answer.get("critic_verdict"),
            json.dumps(final_answer),
        ),
    )
    conn.commit()
    conn.close()


def get_history_for_sku(sku: str, limit: int = 5):
    conn = _connect()
    rows = conn.execute(
        "SELECT timestamp, user_query, recommended_action, confidence, critic_verdict "
        "FROM decisions WHERE sku = ? ORDER BY timestamp DESC LIMIT ?",
        (sku, limit),
    ).fetchall()
    conn.close()
    return [
        {"timestamp": r[0], "query": r[1], "action": r[2], "confidence": r[3], "critic_verdict": r[4]}
        for r in rows
    ]


def get_recent_decisions(limit: int = 20):
    conn = _connect()
    rows = conn.execute(
        "SELECT timestamp, sku, user_query, recommended_action, confidence, critic_verdict "
        "FROM decisions ORDER BY timestamp DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [
        {"timestamp": r[0], "sku": r[1], "query": r[2], "action": r[3], "confidence": r[4], "critic_verdict": r[5]}
        for r in rows
    ]
