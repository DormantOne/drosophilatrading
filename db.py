"""
File: db.py
Role: SQLite persistence for ticks, bars, KG nodes/edges, decisions, reviews, events.
Depends on: sqlite3, json, time, threading, contextlib, config.py
Used by: all modules
Writes persistent state: yes
Calls LLM: no
Must preserve:
- thread-safe connection creation
- schema idempotence
- multi-channel edge support
- router and theory storage
"""

from __future__ import annotations

import json
import sqlite3
import time
import threading
from contextlib import contextmanager
from typing import Any, Iterable

from config import DB_PATH

_LOCAL = threading.local()


def _current_conn() -> sqlite3.Connection | None:
    return getattr(_LOCAL, "conn", None)


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            -- Raw price ticks from CoinGecko
            CREATE TABLE IF NOT EXISTS raw_ticks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                universe_json TEXT NOT NULL,
                prices_json TEXT NOT NULL,
                snapshot_json TEXT NOT NULL
            );

            -- Sampled bars with returns
            CREATE TABLE IF NOT EXISTS bars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                quality TEXT NOT NULL,
                universe_json TEXT NOT NULL,
                prices_json TEXT NOT NULL,
                returns_json TEXT NOT NULL,
                features_json TEXT NOT NULL
            );

            -- Persistent key-value store (net state, nav history, etc.)
            CREATE TABLE IF NOT EXISTS persistent_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_ts REAL NOT NULL
            );

            -- Benchmark portfolios (equal-hold, trajectory heuristic)
            CREATE TABLE IF NOT EXISTS benchmark_state (
                kind TEXT PRIMARY KEY,
                initialized_ts REAL,
                universe_hash TEXT,
                weights_json TEXT NOT NULL,
                nav REAL NOT NULL,
                meta_json TEXT NOT NULL
            );

            -- Organism state singleton
            CREATE TABLE IF NOT EXISTS organism_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                mode TEXT NOT NULL,
                source TEXT NOT NULL,
                current_weights_json TEXT NOT NULL,
                nav REAL NOT NULL,
                last_bar_id INTEGER,
                last_decision_id INTEGER,
                meta_json TEXT NOT NULL
            );

            -- KG Nodes: typed, with embeddings and routers
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                key_text TEXT,
                label TEXT NOT NULL,
                embedding_json TEXT,
                router_json TEXT DEFAULT '{}',
                usefulness REAL DEFAULT 0.0,
                traversal_count INTEGER DEFAULT 0,
                meta_json TEXT NOT NULL
            );

            -- KG Edges: multi-channel with independent weights
            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                from_id INTEGER NOT NULL,
                to_id INTEGER NOT NULL,
                channel TEXT NOT NULL,
                weight REAL NOT NULL,
                confidence REAL DEFAULT 0.5,
                decay_rate REAL DEFAULT 0.995,
                meta_json TEXT NOT NULL
            );

            -- Theories: emerged hypotheses from dreamer
            CREATE TABLE IF NOT EXISTS theories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                description TEXT NOT NULL,
                conditions_json TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                evidence_count INTEGER DEFAULT 0,
                confirmed_count INTEGER DEFAULT 0,
                last_tested_bar INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1,
                source TEXT DEFAULT 'dreamer',
                meta_json TEXT NOT NULL
            );

            -- Decisions
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                mode TEXT NOT NULL,
                room_json TEXT NOT NULL,
                allocation_json TEXT NOT NULL,
                coin_decisions_json TEXT NOT NULL,
                warnings_json TEXT NOT NULL,
                notes_json TEXT NOT NULL,
                source TEXT NOT NULL,
                foveal_used INTEGER DEFAULT 0,
                kg_confidence REAL DEFAULT 0.0,
                benchmark_snapshot_json TEXT NOT NULL
            );

            -- Reviews (outcome tracking)
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL,
                ts REAL NOT NULL,
                horizon_bars INTEGER NOT NULL,
                organism_return REAL NOT NULL,
                equal_return REAL NOT NULL,
                heuristic_return REAL NOT NULL,
                verdict_json TEXT NOT NULL
            );

            -- Per-coin memory by room context
            CREATE TABLE IF NOT EXISTS coin_memory (
                coin_id TEXT NOT NULL,
                room_tag TEXT NOT NULL,
                support REAL NOT NULL DEFAULT 0,
                avoid REAL NOT NULL DEFAULT 0,
                observations INTEGER NOT NULL DEFAULT 0,
                updated_ts REAL NOT NULL,
                PRIMARY KEY (coin_id, room_tag)
            );

            -- Epoch summaries (dream consolidation)
            CREATE TABLE IF NOT EXISTS epoch_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                bar_start INTEGER NOT NULL,
                bar_end INTEGER NOT NULL,
                dominant_room TEXT,
                summary TEXT,
                strategy_json TEXT,
                meta_json TEXT NOT NULL
            );

            -- Event log
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                message TEXT NOT NULL,
                data_json TEXT NOT NULL
            );

            -- Indexes
            CREATE INDEX IF NOT EXISTS idx_ticks_ts ON raw_ticks(ts);
            CREATE INDEX IF NOT EXISTS idx_bars_ts ON bars(ts);
            CREATE INDEX IF NOT EXISTS idx_decisions_ts ON decisions(ts);
            CREATE INDEX IF NOT EXISTS idx_reviews_decision ON reviews(decision_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_kind ON nodes(kind);
            CREATE INDEX IF NOT EXISTS idx_nodes_key ON nodes(key_text);
            CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_id);
            CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_id);
            CREATE INDEX IF NOT EXISTS idx_edges_channel ON edges(channel);
            CREATE INDEX IF NOT EXISTS idx_theories_active ON theories(is_active);
            CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
            CREATE INDEX IF NOT EXISTS idx_epochs_range ON epoch_summaries(bar_start, bar_end);
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO organism_state
            (singleton, mode, source, current_weights_json, nav, meta_json)
            VALUES (1, 'init', 'unavailable', '{}', 1.0, '{}')
            """
        )
        conn.commit()


@contextmanager
def tx() -> Iterable[sqlite3.Connection]:
    existing = _current_conn()
    if existing is not None:
        yield existing
        return
    conn = connect()
    _LOCAL.conn = conn
    try:
        yield conn
        conn.commit()
    finally:
        try:
            conn.close()
        finally:
            _LOCAL.conn = None


def jdump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=False)


def jload(s: str | None, default: Any = None) -> Any:
    if not s:
        return default
    try:
        return json.loads(s)
    except Exception:
        return default


def log_event(kind: str, message: str, data: Any | None = None) -> None:
    payload = data if data is not None else {}
    conn = _current_conn()
    if conn is not None:
        conn.execute(
            "INSERT INTO events (ts, kind, message, data_json) VALUES (?, ?, ?, ?)",
            (time.time(), kind, message, jdump(payload)),
        )
        return
    with tx() as conn:
        conn.execute(
            "INSERT INTO events (ts, kind, message, data_json) VALUES (?, ?, ?, ?)",
            (time.time(), kind, message, jdump(payload)),
        )


def fetch_events(limit: int = 100) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in reversed(rows):
        out.append({"id": r["id"], "ts": r["ts"], "kind": r["kind"],
                     "message": r["message"], "data": jload(r["data_json"], {})})
    return out


def save_persistent(key: str, value: Any) -> None:
    """Save a value to persistent key-value store."""
    with tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO persistent_state (key, value_json, updated_ts) VALUES (?, ?, ?)",
            (key, jdump(value), time.time()),
        )


def load_persistent(key: str, default: Any = None) -> Any:
    """Load a value from persistent key-value store."""
    with connect() as conn:
        row = conn.execute("SELECT value_json FROM persistent_state WHERE key=?", (key,)).fetchone()
    if row is None:
        return default
    return jload(row["value_json"], default)
