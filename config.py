"""
File: config.py
Role: Global configuration for the Mycelium cognitive market lab.
Depends on: os, pathlib
Used by: all modules
Key globals: PORT, DB_PATH, timing intervals, KG parameters, LLM settings
Writes persistent state: no
Calls LLM: no
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
EXPORT_DIR = DATA_DIR / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

PORT = int(os.getenv("DEMON_PORT", "5017"))
HOST = os.getenv("DEMON_HOST", "127.0.0.1")

DB_PATH = str(DATA_DIR / "mycelium.db")
STATE_PATH = str(DATA_DIR / "runtime_state.json")
CACHE_PATH = str(DATA_DIR / "live_cache.json")

# ── CoinGecko ──
CG_API_KEY = os.getenv("CG_DEMO_API_KEY", "").strip()
TOP_N = 30

# ── LLM (cognitive fovea) ──
# Backend: "ollama" or "openai"
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")

# Ollama settings
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")

# OpenAI API settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
OPENAI_API_URL = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")

# Shared LLM settings
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_RETRY_BACKOFF = float(os.getenv("LLM_RETRY_BACKOFF", "2.0"))  # exponential base

# ── Timing (seconds) ──
FEED_SECONDS = int(os.getenv("FEED_SECONDS", "75"))
SAMPLE_SECONDS = int(os.getenv("SAMPLE_SECONDS", "300"))
DECISION_SECONDS = int(os.getenv("DECISION_SECONDS", "900"))
DREAM_SECONDS = int(os.getenv("DREAM_SECONDS", "1800"))
RUNNER_HEARTBEAT_SECONDS = int(os.getenv("RUNNER_HEARTBEAT_SECONDS", "5"))

# ── Analytics ──
BAR_LOOKBACK = 48
ROOM_MIN_BARS = 12

# ── KG parameters ──
GRAPH_AUTHORITY_MAX = float(os.getenv("GRAPH_AUTHORITY_MAX", "0.45"))
VECTOR_DIM = 64                # fingerprint embedding size
VECTOR_MATCH_LIMIT = 8         # top-K similar moments per query
SIMILARITY_THRESHOLD = 0.55    # minimum cosine similarity
ROUTER_MAX_ENTRIES = 20
DECAY_RATE = 0.995
THEORY_MIN_EVIDENCE = 3
THEORY_PRUNE_RATIO = 0.25      # prune theories below this confirmed ratio
EPOCH_SIZE = 80                # bars per epoch for consolidation
MIN_EPOCH_AGE = 160            # don't consolidate recent epochs

# ── Edge channels (the multi-channel edge vocabulary) ──
EDGE_CHANNELS = [
    "correlation",      # co-movement pattern
    "momentum_agree",   # momentum direction agreement
    "vol_coupling",     # volatility structure similarity
    "prediction_align", # net prediction agreement
    "regime_cooccur",   # seen in same regime context
    "outcome_chain",    # decision → outcome linkage
    "theory_support",   # theory prediction confirmed
    "semantic",         # general relational
]

# ── Nets ──
N_CLUSTERS = 5
N_NETS_PER_LENS = 3
NET_PROMOTE_WINDOW = 30
NET_LONGEVITY_THRESHOLD = 60   # ticks of continuous predictability

# ── Executive ──
MAX_STABLECOIN_WEIGHT = float(os.getenv("MAX_STABLECOIN_WEIGHT", "0.55"))
TURNOVER_PENALTY = float(os.getenv("TURNOVER_PENALTY", "0.25"))
ACTION_THRESHOLD = float(os.getenv("ACTION_THRESHOLD", "0.025"))
REBALANCE_BLEND = float(os.getenv("REBALANCE_BLEND", "0.40"))
FOVEAL_CONFIDENCE_FLOOR = 0.15  # min bars before fovea can override autonomic

# ── Concentration reflex (innate, KG can modulate) ──
CONCENTRATION_REFLEX_ONSET = 0.08   # soft penalty starts here (8% — matching dreamer T#9)
CONCENTRATION_REFLEX_STRENGTH = 0.8  # how aggressive the redistribution is (0=off, 1=hard clip)
CONCENTRATION_HHI_WARN = 0.08       # HHI above this triggers dreamer attention

# ── Lead-in ──
LEADIN_BARS = int(os.getenv("LEADIN_BARS", "20"))

# ── Misc ──
PROCESS_LOG_LIMIT = int(os.getenv("PROCESS_LOG_LIMIT", "200"))

FILE_RECAP_MODULES = [
    "config.py", "app.py", "runtime.py", "feed.py", "vectors.py",
    "kg.py", "nets.py", "analytics.py", "llm.py", "dreamer.py",
    "executive.py", "biopsy.py",
]
