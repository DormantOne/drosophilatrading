"""
File: feed.py
Role: Live-only CoinGecko feed, sparkline bootstrap, universe hashing, cached fallback.
Depends on: hashlib, json, time, requests, config.py, db.py
Used by: runtime.py
Writes persistent state: yes (cache file)
Calls LLM: no
Must preserve:
- no synthetic data
- clear live vs live-stale labeling
- stable per-coin identity by CoinGecko id
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import requests

from config import CACHE_PATH, CG_API_KEY, TOP_N
from db import jdump, log_event

CG_URL = "https://api.coingecko.com/api/v3/coins/markets"


class LiveFeedError(RuntimeError):
    pass


def _headers() -> dict[str, str]:
    h = {"Accept": "application/json", "User-Agent": "mycelium/2.0"}
    if CG_API_KEY:
        h["x-cg-demo-api-key"] = CG_API_KEY
    return h


def universe_hash(universe: list[str]) -> str:
    return hashlib.sha1("|".join(universe).encode("utf-8")).hexdigest()[:12]


def fetch_markets(sparkline: bool = False) -> list[dict[str, Any]]:
    r = requests.get(
        CG_URL,
        params={
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": TOP_N,
            "page": 1,
            "sparkline": "true" if sparkline else "false",
            "price_change_percentage": "24h,7d",
        },
        headers=_headers(),
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def _snapshot_from_payload(rows: list[dict[str, Any]], source: str) -> dict[str, Any]:
    universe = [r.get("id", "") for r in rows[:TOP_N] if r.get("id")]
    prices = {r["id"]: float(r.get("current_price") or 0.0) for r in rows[:TOP_N] if r.get("id")}
    symbols = {r["id"]: (r.get("symbol") or "?").upper() for r in rows[:TOP_N] if r.get("id")}
    names = {r["id"]: r.get("name") or r.get("id") for r in rows[:TOP_N] if r.get("id")}
    mcaps = {r["id"]: float(r.get("market_cap") or 0) for r in rows[:TOP_N] if r.get("id")}
    return {
        "ts": time.time(),
        "source": source,
        "universe": universe,
        "universe_hash": universe_hash(universe),
        "prices": prices,
        "symbols": symbols,
        "names": names,
        "mcaps": mcaps,
        "rows": rows[:TOP_N],
    }


def save_cache(snapshot: dict[str, Any]) -> None:
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(snapshot, f)


def load_cache() -> dict[str, Any] | None:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def fetch_live_or_cache() -> dict[str, Any]:
    try:
        rows = fetch_markets(sparkline=False)
        snap = _snapshot_from_payload(rows, "live")
        save_cache(snap)
        return snap
    except Exception as e:
        cache = load_cache()
        if cache:
            cache["source"] = "live-stale"
            cache["error"] = str(e)
            return cache
        raise LiveFeedError(str(e))


def bootstrap_from_sparkline() -> dict[str, Any]:
    rows = fetch_markets(sparkline=True)
    snap = _snapshot_from_payload(rows, "live")
    bars: list[dict[str, Any]] = []
    history_by_coin: dict[str, list[float]] = {}
    for row in rows[:TOP_N]:
        cid = row.get("id")
        if not cid:
            continue
        spark = (((row.get("sparkline_in_7d") or {}).get("price")) or [])
        history_by_coin[cid] = [float(x) for x in spark if x is not None]
    lengths = [len(v) for v in history_by_coin.values() if v]
    if not lengths:
        return {"snapshot": snap, "bars": []}
    n = min(lengths)
    start = max(1, n - 48)
    universe = snap["universe"]
    prev_prices = None
    for i in range(start, n):
        prices = {cid: history_by_coin[cid][i] for cid in universe if len(history_by_coin.get(cid, [])) > i}
        if len(prices) < min(10, len(universe)):
            continue
        rets = {}
        if prev_prices:
            for cid, p in prices.items():
                pp = prev_prices.get(cid)
                rets[cid] = ((p / pp) - 1.0) if pp and pp > 0 else 0.0
        else:
            rets = {cid: 0.0 for cid in prices}
        bars.append({
            "ts": time.time() - (n - i) * 3600,
            "source": "live",
            "quality": "bootstrap",
            "universe": universe,
            "prices": prices,
            "returns": rets,
            "features": {},
        })
        prev_prices = prices
    log_event("bootstrap", "Loaded sparkline bootstrap bars",
              {"bars": len(bars), "universe_hash": snap["universe_hash"]})
    return {"snapshot": snap, "bars": bars}
