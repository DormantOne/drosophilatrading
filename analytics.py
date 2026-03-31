"""
File: analytics.py
Role: Build room weather, coin legends, and trajectory heuristic from sampled bars.
      When trajectory engine data is available, structural fingerprints replace
      crude heuristics for stability, clustering, and independence.
Depends on: numpy, config.py
Used by: runtime.py, executive.py, biopsy.py
Writes persistent state: no
Calls LLM: no
Must preserve:
- all features derive from real sampled bars (+ TE structural data when available)
- coin roles are discovered, not hardcoded
- degenerate rooms flagged via visibility
- graceful fallback when TE has insufficient data
"""

from __future__ import annotations

from typing import Any

import numpy as np

from config import BAR_LOOKBACK, ROOM_MIN_BARS, TOP_N


def _series_from_bars(bars, universe):
    series = {cid: [] for cid in universe}
    for b in bars[-BAR_LOOKBACK:]:
        prices = b["prices"]
        for cid in universe:
            if cid in prices:
                series[cid].append(float(prices[cid]))
    return series


def _returns(arr):
    return [((arr[i] / arr[i - 1]) - 1.0) if arr[i - 1] else 0.0 for i in range(1, len(arr))]


def _straightness(rets):
    if not rets:
        return 0.0
    s = abs(sum(rets))
    return float(s / (sum(abs(x) for x in rets) + 1e-9))


def _drawdown(prices):
    if not prices:
        return 0.0
    peak = prices[0]
    worst = 0.0
    for p in prices:
        peak = max(peak, p)
        worst = min(worst, (p / peak) - 1.0)
    return float(worst)


def _sign_changes(rets):
    if len(rets) < 2:
        return 0.0
    return sum(1 for a, b in zip(rets[:-1], rets[1:]) if (a >= 0) != (b >= 0)) / max(1, len(rets) - 1)


def build_room_and_legends(
    bars: list[dict[str, Any]],
    snapshot: dict[str, Any],
    te_result: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build room weather and coin legends.

    When te_result is provided (from trajectory_engine.compute_all()):
    - Per-coin stability uses structural fingerprint stability, not just vol
    - Cluster membership comes from TE's agglomerative clustering
    - Cross-window agreement enriches independence measurement
    - Room weather incorporates regime_health, cross_agreement, stab_accel
    """
    universe = snapshot["universe"]
    series = _series_from_bars(bars, universe)

    # Build per-coin TE lookup (coin_id -> structural data)
    te_coin = {}
    te_global = None
    if te_result and te_result.get("stab_short") is not None:
        te_global = te_result.get("global", {})
        stab_s = te_result["stab_short"]
        stab_l = te_result.get("stab_long")
        cross = te_result["cross_agreement"]
        memb = te_result["membership"]
        anom = te_result["anomaly"]
        labels = te_result["labels"]
        for i, cid in enumerate(universe[:TOP_N]):
            if i < len(stab_s):
                te_coin[cid] = {
                    "stab_short": float(stab_s[i]),
                    "stab_long": float(stab_l[i]) if stab_l is not None else float(stab_s[i]),
                    "cross": float(cross[i]),
                    "membership": float(memb[i]),
                    "anomaly": float(anom[i]),
                    "cluster_id": int(labels[i]),
                }

    aligned_returns = []
    latest_rets = []
    room_prices = []

    for cid in universe:
        prices = series.get(cid, [])
        rets = _returns(prices)
        room_prices.append(len(prices))
        if len(rets) >= 2:
            aligned_returns.append(rets[-min(12, len(rets)):])
            latest_rets.append(rets[-1])

    visibility = min(1.0, sum(1 for n in room_prices if n >= ROOM_MIN_BARS) / max(1, len(universe)))
    movement = float(np.mean(np.abs(latest_rets))) if latest_rets else 0.0
    breadth = float(np.mean([1.0 if x > 0 else 0.0 for x in latest_rets])) if latest_rets else 0.0
    dispersion = float(np.std(latest_rets)) if latest_rets else 0.0
    market_return = float(np.mean(latest_rets)) if latest_rets else 0.0

    avg_corr = 0.0
    if len(aligned_returns) >= 3:
        mat = np.array([np.pad(np.array(x, dtype=float), (12 - len(x), 0)) for x in aligned_returns])
        corr = np.corrcoef(mat)
        avg_corr = float(np.nanmean(corr[np.triu_indices_from(corr, k=1)])) if corr.size > 1 else 0.0

    quietness = max(0.0, 1.0 - min(1.0, movement * 250))
    pressure = min(1.0, max(0.0, (-market_return * 80) + avg_corr * 0.5 + dispersion * 10))
    thunder = min(1.0, pressure * (0.5 + avg_corr))
    wind = min(1.0, max(0.0, abs(market_return) * 120 + (breadth - 0.5) * 0.8))

    # Enrich room weather with TE structural data
    regime_health = 0.0
    cross_agreement = 0.0
    stab_accel = 0.0
    if te_global:
        regime_health = te_global.get("regime_health", 0.0)
        cross_agreement = te_global.get("cross_agreement", 0.0)
        stab_accel = te_global.get("stab_accel", 0.0)
        # TE cross-agreement enriches humidity (structural, not just returns)
        avg_corr = avg_corr * 0.5 + cross_agreement * 0.5
        # Low regime health = structural breakdown = higher pressure
        pressure = min(1.0, pressure + (1.0 - regime_health) * 0.2)
        # Stability acceleration adds wind — structure is changing
        wind = min(1.0, wind + abs(stab_accel) * 2.0)
        thunder = min(1.0, pressure * (0.5 + avg_corr))

    room = {
        "visibility": round(visibility, 4),
        "temperature": round(movement * 1000, 4),
        "humidity": round(avg_corr, 4),
        "pressure": round(pressure, 4),
        "thunder": round(thunder, 4),
        "wind": round(wind, 4),
        "breadth": round(breadth, 4),
        "dispersion": round(dispersion, 6),
        "market_return": round(market_return, 6),
        "quietness": round(quietness, 4),
        "regime_health": round(regime_health, 4),
        "cross_agreement": round(cross_agreement, 4),
        "stab_accel": round(stab_accel, 6),
        "room_tag": _room_tag(visibility, pressure, breadth, avg_corr, quietness, regime_health),
    }

    mean_room_ret = float(np.mean(latest_rets)) if latest_rets else 0.0
    legends: list[dict[str, Any]] = []

    for cid in universe:
        prices = series.get(cid, [])
        rets = _returns(prices)
        short = float(sum(rets[-3:])) if rets else 0.0
        medium = float(sum(rets[-8:])) if rets else 0.0
        long_m = float(sum(rets[-20:])) if rets else 0.0
        vol = float(np.std(rets[-12:])) if rets else 0.0
        straight = _straightness(rets[-12:])
        reversal = _sign_changes(rets[-12:])
        dd = _drawdown(prices[-20:])
        latest = rets[-1] if rets else 0.0

        te = te_coin.get(cid)

        # STABILITY: structural fingerprint when available
        if te:
            vol_stability = max(0.0, 1.0 - min(1.0, vol * 120))
            structural_stability = te["stab_short"]
            stability = structural_stability * 0.65 + vol_stability * 0.35
        else:
            stability = max(0.0, 1.0 - min(1.0, vol * 120))

        # BALLAST: structural stability + low drift + low vol
        if te:
            ballast = max(0.0, stability * (1.0 - abs(medium) * 30) * (1.0 - min(1.0, vol * 60)))
        else:
            ballast = max(0.0, stability * (1.0 - abs(medium) * 30))

        # INDEPENDENCE: cross-window agreement when available
        if te:
            independence = max(0.0, min(1.0,
                (1.0 - te["membership"]) * 0.4 + te["anomaly"] * 0.3 + (1.0 - te["cross"]) * 0.3
            ))
        else:
            independence = 0.5
            if len(rets) >= 4:
                recent = np.array(rets[-min(8, len(rets)):], dtype=float)
                room_path = np.full_like(recent, mean_room_ret)
                if np.std(recent) > 1e-8:
                    if np.std(room_path) < 1e-8:
                        independence = min(1.0, abs(float(np.mean(recent))) * 10 + 0.5)
                    else:
                        try:
                            corr_val = float(np.corrcoef(recent, room_path)[0, 1])
                            independence = max(0.0, 1.0 - abs(corr_val))
                        except Exception:
                            independence = 0.5

        cluster = _learn_cluster(short, medium, vol, straight, dd, stability, ballast, te)
        role = _learn_role(cluster, short, medium, ballast, independence, vol)

        symbol = snapshot["symbols"].get(cid, cid.upper())
        legend = {
            "coin_id": cid, "symbol": symbol,
            "name": snapshot["names"].get(cid, cid),
            "cluster_family": cluster, "role": role,
            "short_momentum": round(short, 6),
            "medium_momentum": round(medium, 6),
            "long_momentum": round(long_m, 6),
            "straightness": round(straight, 4),
            "stability": round(stability, 4),
            "reversal_tendency": round(reversal, 4),
            "drawdown": round(dd, 4),
            "room_corr": round(1.0 - independence, 4),
            "independence": round(independence, 4),
            "ballast_score": round(ballast, 4),
            "volatility": round(vol, 6),
            "latest_return": round(latest, 6),
            "te_stab_short": round(te["stab_short"], 4) if te else None,
            "te_cross": round(te["cross"], 4) if te else None,
            "te_membership": round(te["membership"], 4) if te else None,
            "te_cluster_id": te["cluster_id"] if te else None,
        }
        legends.append(legend)
    return room, legends


def _learn_cluster(short, medium, vol, straight, dd, stability, ballast, te=None):
    if te:
        coherence = te["stab_short"] * te["membership"]
        if ballast > 0.75 and vol < 0.008 and te["stab_short"] > 0.8:
            return "ballast"
        if coherence > 0.5 and medium > 0 and straight > 0.40:
            return "leaders"
        if coherence < 0.25 and short < 0 and medium < 0:
            return "laggards"
        if te["anomaly"] > 0.7 and vol > 0.05:
            return "chaotic"
        if stability > 0.65 and abs(medium) < 0.02:
            return "anchors"
        return "independents"
    if ballast > 0.85 and vol < 0.005:
        return "ballast"
    if medium > 0 and straight > 0.50 and vol < 0.08:
        return "leaders"
    if short < 0 and medium < 0 and dd < -0.10:
        return "laggards"
    if vol > 0.07 and straight < 0.3:
        return "chaotic"
    if stability > 0.7 and abs(medium) < 0.02:
        return "anchors"
    return "independents"


def _learn_role(cluster, short, medium, ballast, independence, vol):
    if cluster == "ballast":
        return "ballast"
    if cluster == "anchors":
        return "guard"
    if cluster == "leaders":
        return "leader"
    if cluster == "laggards" and short > medium:
        return "reversal_probe"
    if independence > 0.70:
        return "independent"
    if ballast > 0.45:
        return "guard"
    return "participant"


def _room_tag(visibility, pressure, breadth, avg_corr, quietness, regime_health=0.0):
    if visibility < 0.4:
        return "fog"
    if quietness > 0.8:
        return "flat_room"
    if pressure > 0.75 or (regime_health > 0 and regime_health < 0.15):
        return "storm"
    if breadth > 0.6 and avg_corr < 0.35:
        return "trend_spread"
    if breadth < 0.35 and avg_corr > 0.45:
        return "crowded_fear"
    return "mixed_room"


def trajectory_heuristic_weights(legends):
    scored = []
    for lg in legends:
        score = ((lg["straightness"] * 1.4) + (lg["medium_momentum"] * 12)
                 + (lg["stability"] * 0.7) - (lg["reversal_tendency"] * 0.5))
        scored.append((lg["coin_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = {cid for cid, _ in scored[:3]}
    bottom = {cid for cid, _ in scored[-3:]}
    weights = {}
    base_other = 0.4 / max(1, len(legends) - len(bottom) - len(top))
    for lg in legends:
        cid = lg["coin_id"]
        if cid in top:
            weights[cid] = 0.2
        elif cid in bottom:
            weights[cid] = 0.0
        else:
            weights[cid] = base_other
    total = sum(weights.values()) or 1.0
    return {k: v / total for k, v in weights.items()}
