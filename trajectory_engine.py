"""
File: trajectory_engine.py
Role: Dual-window correlation fingerprints for market structure detection.
      Short window (20 ticks): what's happening NOW
      Long window (60 ticks): what's ESTABLISHED
Depends on: numpy
Used by: nets.py, runtime.py
Writes persistent state: no
Calls LLM: no
"""

from __future__ import annotations

import numpy as np
from collections import deque

from config import TOP_N, N_CLUSTERS

SHORT_WINDOW = 20
LONG_WINDOW = 60
STABILITY_LAG = 15
MAX_TICKS = 500

returns_buffer: deque = deque(maxlen=MAX_TICKS)


def push_returns(step_returns: list[float] | np.ndarray) -> None:
    r = np.array(step_returns[:TOP_N], dtype=np.float64)
    if len(r) < TOP_N:
        r = np.pad(r, (0, TOP_N - len(r)))
    returns_buffer.append(r)


def _compute_fingerprints(returns_mat: np.ndarray) -> np.ndarray | None:
    T, N = returns_mat.shape
    if T < 8:
        return None
    stds = np.std(returns_mat, axis=0)
    safe = returns_mat.copy()
    for i in range(N):
        if stds[i] < 1e-12:
            safe[:, i] = np.random.randn(T) * 1e-10
    corr = np.corrcoef(safe.T)
    np.fill_diagonal(corr, 0)
    return np.nan_to_num(corr, 0)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.5
    return float(np.clip((np.dot(a, b) / (na * nb) + 1) / 2, 0, 1))


def _compute_stability(fp_now: np.ndarray, fp_then: np.ndarray):
    N = fp_now.shape[0]
    stability = np.zeros(N)
    delta_mag = np.zeros(N)
    for i in range(N):
        stability[i] = _cosine_sim(fp_now[i], fp_then[i])
        delta_mag[i] = float(np.linalg.norm(fp_now[i] - fp_then[i]))
    return stability, delta_mag


def _compute_clusters(fingerprints: np.ndarray):
    N = fingerprints.shape[0]
    norms = np.linalg.norm(fingerprints, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normed = fingerprints / norms
    sim = normed @ normed.T
    labels = np.arange(N)
    for _ in range(N - N_CLUSTERS):
        best_s, bi, bj = -2, 0, 1
        for i in range(N):
            for j in range(i + 1, N):
                if labels[i] != labels[j] and sim[i, j] > best_s:
                    best_s, bi, bj = sim[i, j], i, j
        old = labels[bj]
        labels[labels == old] = labels[bi]
    unique = np.unique(labels)
    remap = {old: new for new, old in enumerate(unique)}
    labels = np.array([remap[l] for l in labels])
    membership = np.zeros(N)
    for i in range(N):
        members = np.where(labels == labels[i])[0]
        if len(members) > 1:
            membership[i] = float(np.mean([sim[i, j] for j in members if j != i]))
    anomaly = 1.0 - membership
    return labels, membership, anomaly


def compute_all() -> dict | None:
    buf = list(returns_buffer)
    n_buf = len(buf)
    short_needed = SHORT_WINDOW + STABILITY_LAG
    if n_buf < short_needed:
        return None
    try:
        short_now = np.array(buf[-SHORT_WINDOW:])
        short_lag = np.array(buf[-(SHORT_WINDOW + STABILITY_LAG):-STABILITY_LAG])
        fp_short = _compute_fingerprints(short_now)
        fp_short_lag = _compute_fingerprints(short_lag)
        if fp_short is None or fp_short_lag is None:
            return None
        stab_short, delta_short = _compute_stability(fp_short, fp_short_lag)

        has_long = n_buf >= (LONG_WINDOW + STABILITY_LAG)
        stab_long = delta_long = fp_long = None
        cross_agreement = np.full(TOP_N, 0.5)

        if has_long:
            long_now = np.array(buf[-LONG_WINDOW:])
            long_lag = np.array(buf[-(LONG_WINDOW + STABILITY_LAG):-STABILITY_LAG])
            fp_long = _compute_fingerprints(long_now)
            fp_long_lag = _compute_fingerprints(long_lag)
            if fp_long is not None and fp_long_lag is not None:
                stab_long, delta_long = _compute_stability(fp_long, fp_long_lag)
                for i in range(TOP_N):
                    cross_agreement[i] = _cosine_sim(fp_short[i], fp_long[i])

        fp_best = fp_long if fp_long is not None else fp_short
        labels, membership, anomaly = _compute_clusters(fp_best)

        clusters = []
        for c in range(N_CLUSTERS):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                clusters.append({"id": c, "size": 0, "members": [],
                                 "stab_short": 0.5, "stab_long": 0.5,
                                 "delta_short": 0, "cross": 0.5,
                                 "membership": 0, "anomaly": 1, "coherence": 0})
                continue
            cs = float(np.mean(stab_short[members]))
            cl = float(np.mean(stab_long[members])) if stab_long is not None else cs
            cd = float(np.mean(delta_short[members]))
            cx = float(np.mean(cross_agreement[members]))
            cm = float(np.mean(membership[members]))
            ca = float(np.mean(anomaly[members]))
            clusters.append({"id": c, "size": len(members),
                             "members": [int(m) for m in members],
                             "stab_short": round(cs, 4), "stab_long": round(cl, 4),
                             "delta_short": round(cd, 4), "cross": round(cx, 4),
                             "membership": round(cm, 4), "anomaly": round(ca, 4),
                             "coherence": round(cs * cm, 4)})

        ms = float(np.mean(stab_short))
        ml = float(np.mean(stab_long)) if stab_long is not None else ms
        mx = float(np.mean(cross_agreement))
        mm = float(np.mean(membership))

        glob = {
            "stab_short": round(ms, 4), "stab_long": round(ml, 4),
            "stab_accel": round(ms - ml, 6), "cross_agreement": round(mx, 4),
            "n_stable": int(np.sum(stab_short > 0.7)),
            "n_unstable": int(np.sum(stab_short < 0.4)),
            "mean_membership": round(mm, 4),
            "regime_health": round(ms * mx * mm, 4),
            "has_long": has_long,
        }

        return {
            "stab_short": stab_short, "stab_long": stab_long,
            "delta_short": delta_short, "cross_agreement": cross_agreement,
            "membership": membership, "anomaly": anomaly,
            "labels": labels, "clusters": clusters,
            "global": glob, "n_ticks": n_buf,
        }
    except Exception:
        import traceback; traceback.print_exc()
        return None
