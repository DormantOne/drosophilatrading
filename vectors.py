"""
File: vectors.py
Role: Market fingerprint computation and vector similarity search.
      Replaces LLM's "find similar conditions" with deterministic cosine search.
Depends on: numpy, config.py
Used by: kg.py, analytics.py, runtime.py
Writes persistent state: no (embeddings stored via kg.py)
Calls LLM: no
Must preserve:
- fingerprints are pure math from returns/prices
- similarity search is fast and deterministic
- embeddings are compact and comparable across time
"""

from __future__ import annotations

from typing import Any

import numpy as np

from config import VECTOR_DIM, TOP_N


def compute_market_fingerprint(
    returns: dict[str, float],
    universe: list[str],
    prices: dict[str, float] | None = None,
    room: dict[str, Any] | None = None,
    bar_history: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Build a VECTOR_DIM-dimensional fingerprint from current market state.

    Layout (64 dims):
      [0:30]   per-coin returns (zero-padded if <30 coins)
      [30:35]  room weather: visibility, pressure, breadth, humidity, wind
      [35:40]  distribution stats: mean, std, skew, kurtosis, max_drawdown
      [40:50]  cross-correlation structure (top 10 eigenvalues of return corr)
      [50:55]  momentum profile: % positive, straightness, reversal_rate, spread, trend
      [55:60]  volatility structure: avg_vol, vol_of_vol, high_low_spread, regime_age, accel
      [60:64]  spare / future use
    """
    vec = np.zeros(VECTOR_DIM, dtype=np.float64)

    # ── Per-coin returns ──
    rets_arr = np.array([returns.get(cid, 0.0) for cid in universe[:TOP_N]], dtype=np.float64)
    if len(rets_arr) < TOP_N:
        rets_arr = np.pad(rets_arr, (0, TOP_N - len(rets_arr)))
    vec[0:30] = rets_arr[:30] * 100  # scale for numerical stability

    # ── Room weather ──
    if room:
        vec[30] = room.get("visibility", 0.5)
        vec[31] = room.get("pressure", 0.0)
        vec[32] = room.get("breadth", 0.5)
        vec[33] = room.get("humidity", 0.0)
        vec[34] = room.get("wind", 0.0)

    # ── Distribution stats ──
    if rets_arr.size > 0:
        vec[35] = float(np.mean(rets_arr)) * 100
        std = float(np.std(rets_arr))
        vec[36] = std * 100
        if std > 1e-10:
            vec[37] = float(np.mean(((rets_arr - np.mean(rets_arr)) / std) ** 3))  # skew
            vec[38] = float(np.mean(((rets_arr - np.mean(rets_arr)) / std) ** 4)) - 3  # excess kurtosis
        vec[39] = float(np.min(rets_arr)) * 100  # worst return as drawdown proxy

    # ── Cross-correlation eigenvalues ──
    if bar_history and len(bar_history) >= 8:
        mat = _build_return_matrix(bar_history, universe, window=min(20, len(bar_history)))
        if mat is not None and mat.shape[0] >= 5:
            try:
                corr = np.corrcoef(mat.T)
                corr = np.nan_to_num(corr, nan=0.0)
                eigvals = np.sort(np.linalg.eigvalsh(corr))[::-1]
                n_eig = min(10, len(eigvals))
                vec[40:40 + n_eig] = eigvals[:n_eig] / max(1, len(eigvals))
            except Exception:
                pass

    # ── Momentum profile ──
    if rets_arr.size > 1:
        vec[50] = float(np.mean(rets_arr > 0))  # % positive
        cumret = float(np.sum(rets_arr))
        path_length = float(np.sum(np.abs(rets_arr))) + 1e-9
        vec[51] = abs(cumret) / path_length  # straightness
        if len(rets_arr) > 2:
            signs = np.sign(rets_arr)
            vec[52] = float(np.mean(signs[1:] != signs[:-1]))  # reversal rate
        vec[53] = float(np.max(rets_arr) - np.min(rets_arr)) * 100  # spread
        vec[54] = cumret * 100  # trend direction

    # ── Volatility structure ──
    if bar_history and len(bar_history) >= 4:
        recent_vols = []
        for b in bar_history[-12:]:
            brets = list(b.get("returns", {}).values())
            if brets:
                recent_vols.append(float(np.std(brets)))
        if recent_vols:
            vec[55] = float(np.mean(recent_vols)) * 100
            vec[56] = float(np.std(recent_vols)) * 100 if len(recent_vols) > 1 else 0
            vec[57] = float(max(recent_vols) - min(recent_vols)) * 100
            vec[58] = len(bar_history)  # proxy for regime age
            if len(recent_vols) >= 3:
                vec[59] = (recent_vols[-1] - recent_vols[0]) * 100  # vol acceleration

    return vec


def _build_return_matrix(
    bar_history: list[dict[str, Any]], universe: list[str], window: int = 20
) -> np.ndarray | None:
    """Build T×N matrix of returns from bar history."""
    bars = bar_history[-window:]
    if len(bars) < 5:
        return None
    rows = []
    for b in bars:
        rets = b.get("returns", {})
        row = [rets.get(cid, 0.0) for cid in universe[:TOP_N]]
        rows.append(row)
    mat = np.array(rows, dtype=np.float64)
    if mat.shape[0] < 5 or mat.shape[1] < 3:
        return None
    return mat


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, mapped to [0, 1]."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.clip((np.dot(a, b) / (na * nb) + 1) / 2, 0.0, 1.0))


def find_similar(
    query: np.ndarray,
    candidates: list[tuple[int, np.ndarray]],
    top_k: int = 8,
    threshold: float = 0.55,
) -> list[tuple[int, float]]:
    """Find top-K most similar embeddings above threshold.

    Args:
        query: the fingerprint to match
        candidates: list of (node_id, embedding) tuples
        top_k: maximum results
        threshold: minimum similarity

    Returns:
        list of (node_id, similarity) sorted by similarity desc
    """
    if not candidates:
        return []
    scored = []
    for node_id, emb in candidates:
        sim = cosine_similarity(query, emb)
        if sim >= threshold:
            scored.append((node_id, sim))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def embedding_from_json(s: str | None) -> np.ndarray | None:
    """Deserialize an embedding from JSON string."""
    if not s:
        return None
    try:
        import json
        arr = json.loads(s)
        return np.array(arr, dtype=np.float64)
    except Exception:
        return None


def embedding_to_json(arr: np.ndarray) -> str:
    """Serialize an embedding to compact JSON string."""
    import json
    return json.dumps([round(float(x), 6) for x in arr])
