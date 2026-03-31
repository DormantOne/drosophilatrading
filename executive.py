"""
File: executive.py
Role: Blends autonomic (KG + heuristic + nets) and foveal (LLM) signals into
      final per-coin allocation. KG confidence gates the balance.
Depends on: numpy, config.py, kg.py, llm.py
Used by: runtime.py, biopsy.py
Writes persistent state: no
Calls LLM: indirectly via llm.py
Must preserve:
- autonomic system is always the backbone
- foveal input weighted by trust and activation confidence
- stale/low-visibility rooms reduce all authority
- net longevity influences allocation conviction
"""

from __future__ import annotations

from typing import Any

import numpy as np

from config import (
    ACTION_THRESHOLD, GRAPH_AUTHORITY_MAX, MAX_STABLECOIN_WEIGHT,
    REBALANCE_BLEND, TURNOVER_PENALTY, FOVEAL_CONFIDENCE_FLOOR,
    CONCENTRATION_REFLEX_ONSET, CONCENTRATION_REFLEX_STRENGTH,
)
import learned_params


def choose_mode(room: dict[str, Any], warnings: list[dict],
                 organism_nav: float, equal_nav: float,
                 kg_confidence: float = 0.0,
                 net_signal: dict | None = None) -> tuple[str, dict[str, Any]]:
    """Select operating mode based on room + KG confidence + net longevity."""
    vis = room.get("visibility", 0.0)
    stale = any(w["code"] == "stale_feed" for w in warnings)
    low_info = vis < 0.58 or room.get("quietness", 1.0) > 0.88
    under = (organism_nav - equal_nav) < -0.01

    # Net longevity collapse = regime change signal → go cautious
    longevity_collapse = net_signal.get("any_collapsed", False) if net_signal else False

    if stale and low_info:
        return "watch", {"reason": "stale feed plus low-information room", "confidence_budget": 0.15}
    if longevity_collapse:
        return "caution", {"reason": "net longevity collapse signals regime change", "confidence_budget": 0.25}
    if room.get("pressure", 0) > 0.82:
        return "run", {"reason": "pressure high and defense warranted", "confidence_budget": 0.2}
    if low_info:
        return "hold", {"reason": "not enough shape in the room", "confidence_budget": 0.25}
    if under and any(w["code"] == "benchmark_underperforming" for w in warnings):
        return "recover", {"reason": "benchmark embarrassment demands cautious recovery", "confidence_budget": 0.35}
    if kg_confidence > 0.5:
        return "deliberate", {"reason": "KG has good evidence base", "confidence_budget": min(0.75, 0.35 + kg_confidence * 0.5)}
    return "deliberate", {"reason": "enough shape to let deliberation steer", "confidence_budget": min(0.7, 0.35 + vis * 0.4)}


def build_allocation(
    room: dict[str, Any],
    legends: list[dict[str, Any]],
    memory: dict[str, dict[str, float]],
    current_weights: dict[str, float],
    warnings: list[dict],
    mode_meta: dict[str, Any],
    kg_package: dict[str, Any] | None = None,
    foveal_result: dict[str, Any] | None = None,
    net_signal: dict | None = None,
    net_adjustments: "np.ndarray | None" = None,
    universe: list[str] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]], dict[str, Any]]:
    """Build final allocation blending all signals.

    Signal sources (in priority order):
    1. Trajectory heuristic (always present, always honest)
    2. KG-driven signal (from multi-step query)
    3. Net cerebellum adjustments (per-coin nudges from evolutionary nets)
    4. Net longevity influence (scalar conviction boost)
    5. Foveal adjustments (LLM, if activated and trusted)
    6. Coin memory from past room experiences
    """

    # ── Graph authority cap ──
    graph_cap = GRAPH_AUTHORITY_MAX * room.get("visibility", 0.0)
    if any(w["code"] in ("stale_feed", "theater_risk") for w in warnings):
        graph_cap *= 0.35
    if any(w["code"] == "benchmark_underperforming" for w in warnings):
        graph_cap *= 0.65

    # ── Determine stable weight target ──
    stable_weight_target = 0.0
    if mode_meta.get("reason", "").startswith("stale") or room.get("pressure", 0) > 0.75:
        stable_weight_target = min(MAX_STABLECOIN_WEIGHT, 0.25 + room.get("pressure", 0) * 0.4)
    elif mode_meta.get("reason", "").startswith("not enough shape"):
        stable_weight_target = 0.18
    elif mode_meta.get("reason", "").startswith("net longevity collapse"):
        stable_weight_target = 0.22

    # ── Score each coin ──
    tag = room.get("room_tag", "")
    lw = learned_params.get_scoring_weights(tag)  # learned multipliers
    lp = learned_params.get_exec_params(tag)       # learned exec params

    scored: list[tuple[str, float, dict, dict]] = []
    for lg in legends:
        cid = lg["coin_id"]
        mem = memory.get(cid, {})

        # Core trajectory signal
        trajectory = ((lg["straightness"] * 1.3) + (lg["medium_momentum"] * 10)
                       + (lg["stability"] * 0.8) - (lg["reversal_tendency"] * 0.5))

        # Climate-adaptive signal
        climate = 0.0
        if tag == "trend_spread" and lg["role"] in ("leader", "independent"):
            climate += 0.9
        if tag in ("storm", "crowded_fear") and lg["role"] in ("ballast", "guard"):
            climate += 0.7
        # flat_room: small bonus for independence, but NOT the dominant signal
        if tag == "flat_room" and lg["independence"] > 0.7:
            climate += 0.15

        defense = lg["ballast_score"] * (0.8 + room.get("pressure", 0))
        contrarian = max(0.0, (-lg["short_momentum"] * 8)) * max(0.0, lg["medium_momentum"] * 5 + 0.2)
        # Independence: useful but capped so it can't dominate the score
        raw_indep = lg["independence"] * (0.5 + room.get("quietness", 0))
        independence = min(0.65, raw_indep)
        graph = min(graph_cap, (mem.get("support", 0.0) - mem.get("avoid", 0.0)))

        # ── KG signal ──
        kg_boost = 0.0
        if kg_package and kg_package.get("allocation_signal"):
            kg_w = kg_package["allocation_signal"].get(cid, 0.0)
            kg_conf = kg_package.get("confidence", 0.0)
            kg_boost = kg_w * kg_conf * graph_cap * 3.0

        # ── Net cerebellum: per-coin nudges from evolutionary nets ──
        # Like the cerebellum: doesn't reason, but learns fine motor control
        # over which coins/clusters to favor. Weighted by longevity (a net
        # that's been predictive for 60+ ticks is a much stronger signal).
        cerebellum = 0.0
        if net_adjustments is not None and universe:
            try:
                coin_idx = universe.index(cid)
                if coin_idx < len(net_adjustments):
                    raw_nudge = float(net_adjustments[coin_idx])
                    # Scale by longevity: nets that have been right longer get more authority
                    longevity_scale = 1.0
                    if net_signal:
                        active_longevity = net_signal.get("active_mean_longevity", 0)
                        # Ramp: 0 longevity = 0.3x, 60+ longevity = 1.5x
                        longevity_scale = min(1.5, 0.3 + active_longevity * 0.02)
                    cerebellum = raw_nudge * longevity_scale * 8.0  # scale to match other signals
            except (ValueError, IndexError):
                pass

        # ── Longevity conviction boost (scalar, not per-coin) ──
        longevity_boost = 0.0
        if net_signal and net_signal.get("n_above_threshold", 0) > 0:
            longevity_boost = min(0.3, net_signal.get("active_mean_longevity", 0) * 0.005)

        # ── Apply learned weights to each scoring term ──
        # The learned weights (lw) are multipliers that the system discovers
        # from correlating each term's contribution with win/loss outcomes.
        # A weight of 1.0 = no change from default. 0.3 = term mostly suppressed.
        # 2.0 = term doubled. This replaces hardcoded knobs with experience.
        defense_scaled = defense * (0.25 if lg["role"] not in ("ballast", "guard") else 0.7)

        raw = (trajectory * lw.get("trajectory", 1.0)
               + climate * lw.get("climate", 1.0)
               + defense_scaled * lw.get("defense", 1.0)
               + contrarian * lw.get("contrarian", 1.0)
               + independence * lw.get("independence", 1.0)
               + graph * lw.get("graph", 1.0)
               + kg_boost * lw.get("kg_boost", 1.0)
               + cerebellum * lw.get("cerebellum", 1.0)
               + longevity_boost * lw.get("longevity_boost", 1.0))

        if lg["cluster_family"] == "chaotic":
            raw -= 0.55
        if lg["cluster_family"] == "laggards" and tag == "storm":
            raw -= 0.75

        reasons = {
            "trajectory": round(trajectory * lw.get("trajectory", 1.0), 4),
            "climate": round(climate * lw.get("climate", 1.0), 4),
            "defense": round(defense_scaled * lw.get("defense", 1.0), 4),
            "contrarian": round(contrarian * lw.get("contrarian", 1.0), 4),
            "independence": round(independence * lw.get("independence", 1.0), 4),
            "graph": round(graph * lw.get("graph", 1.0), 4),
            "kg_boost": round(kg_boost * lw.get("kg_boost", 1.0), 4),
            "cerebellum": round(cerebellum * lw.get("cerebellum", 1.0), 4),
            "longevity_boost": round(longevity_boost * lw.get("longevity_boost", 1.0), 4),
        }
        scored.append((cid, raw, reasons, lg))

    # ── Separate stables from non-stables ──
    positives = [(cid, max(0.0, score), rs, lg) for cid, score, rs, lg in scored]
    nonstable = [(cid, sc, rs, lg) for cid, sc, rs, lg in positives if lg["role"] not in ("ballast", "guard")]
    stable = [(cid, sc, rs, lg) for cid, sc, rs, lg in positives if lg["role"] in ("ballast", "guard")]

    nonstable_total = sum(sc for _, sc, _, _ in nonstable) or 1.0
    stable_total = sum(sc for _, sc, _, _ in stable) or 1.0
    weights: dict[str, float] = {}
    for cid, sc, _, _ in nonstable:
        weights[cid] = (1.0 - stable_weight_target) * (sc / nonstable_total)
    for cid, sc, _, _ in stable:
        weights[cid] = stable_weight_target * (sc / stable_total)

    # ── Mode-based inertia ──
    reason = mode_meta.get("reason", "")
    if reason.startswith("not enough shape"):
        for cid in weights:
            weights[cid] = current_weights.get(cid, 0.0) * 0.8 + weights[cid] * 0.2
    elif reason.startswith("benchmark embarrassment"):
        for cid in weights:
            weights[cid] = current_weights.get(cid, 0.0) * 0.4 + weights[cid] * 0.6
    elif reason.startswith("net longevity collapse"):
        for cid in weights:
            weights[cid] = current_weights.get(cid, 0.0) * 0.6 + weights[cid] * 0.4
    else:
        learned_blend = lp.get("rebalance_blend", REBALANCE_BLEND)
        for cid in weights:
            weights[cid] = current_weights.get(cid, 0.0) * (1 - learned_blend) + weights[cid] * learned_blend

    # ── Foveal adjustments (if activated and trusted) ──
    foveal_used = False
    if (foveal_result and foveal_result.get("activated")
            and foveal_result.get("confidence", 0) > FOVEAL_CONFIDENCE_FLOOR):
        from llm import foveal_stats
        trust = foveal_stats.get("trust_score", 0.5)
        foveal_conf = foveal_result["confidence"]
        foveal_weight = trust * foveal_conf * 0.3  # max 30% influence even at full trust
        for cid, adj in foveal_result.get("allocation_adjustments", {}).items():
            if cid in weights:
                weights[cid] = weights[cid] + adj * foveal_weight
        foveal_used = True

    # ── Turnover penalty ──
    # Prevent portfolio thrashing: if proposed changes exceed 60% turnover,
    # blend back toward current weights. This is the immune system against
    # scoring biases that try to rotate the entire portfolio every cycle.
    turnover = sum(abs(weights.get(cid, 0.0) - current_weights.get(cid, 0.0))
                   for cid in set(weights) | set(current_weights))
    if turnover > 0.6:
        # At turnover 0.6, blend = 0.8 (80% of target applied)
        # At turnover 1.2, blend = 0.4 (only 40% of target applied)
        # At turnover 1.8+, blend = 0.2 (minimal change)
        blend = max(0.2, 1.0 - (turnover - 0.6) * TURNOVER_PENALTY * 2)
        for cid in weights:
            weights[cid] = current_weights.get(cid, 0.0) * (1 - blend) + weights[cid] * blend

    # ── Normalize ──
    total = sum(max(0.0, v) for v in weights.values()) or 1.0
    weights = {k: max(0.0, v) / total for k, v in weights.items()}

    # ══════════════════════════════════════════════════════════════
    # CONCENTRATION REFLEX — innate, soft, KG-modulatable
    # Like a baby's grasp reflex: present from birth, useful before
    # the KG learns fine portfolio control, fades as learned theories
    # take over. Not a hard cap — a slope that makes extreme weights
    # progressively more expensive.
    # ══════════════════════════════════════════════════════════════
    conc_metrics = _concentration_metrics(weights)
    reflex_strength = CONCENTRATION_REFLEX_STRENGTH

    # KG can modulate the reflex: if theories say concentration works
    # in this regime, weaken the reflex. If theories say it hurts, strengthen it.
    if kg_package:
        for theory in kg_package.get("theories_applied", []):
            if not theory.get("applies"):
                continue
            pred = theory.get("prediction", "")
            conf = theory.get("confidence", 0.5)
            if pred == "concentration_helps":
                reflex_strength *= max(0.2, 1.0 - conf * 0.6)  # weaken reflex
            elif pred == "concentration_hurts":
                reflex_strength = min(1.0, reflex_strength + conf * 0.3)  # strengthen

    # Apply the reflex: redistribute excess above onset threshold
    # Onset is learned per room — the system discovers what concentration
    # level works in each regime rather than using a hardcoded threshold.
    learned_onset = lp.get("concentration_onset", CONCENTRATION_REFLEX_ONSET)
    if conc_metrics["max_weight"] > learned_onset and reflex_strength > 0.01:
        weights = _apply_concentration_reflex(weights, reflex_strength, onset=learned_onset)
        conc_metrics = _concentration_metrics(weights)  # recompute after reflex

    # ── Build coin decisions ──
    coin_decisions = []
    for cid, score, reasons, lg in sorted(scored, key=lambda x: x[1], reverse=True):
        target = weights.get(cid, 0.0)
        current = current_weights.get(cid, 0.0)
        delta = target - current
        if delta > ACTION_THRESHOLD:
            action = "add"
        elif delta < -ACTION_THRESHOLD:
            action = "trim"
        elif target > 0.002:
            action = "hold"
        else:
            action = "ignore"
        coin_decisions.append({
            "coin_id": cid, "symbol": lg["symbol"], "action": action,
            "target_weight": round(target, 6), "current_weight": round(current, 6),
            "delta": round(delta, 6), "score": round(score, 6),
            "reasons": reasons,
            "cluster_family": lg["cluster_family"], "role": lg["role"],
        })

    decision_meta = {
        "graph_authority_used": round(graph_cap, 4),
        "stable_weight_target": round(stable_weight_target, 4),
        "turnover": round(turnover, 4),
        "foveal_used": foveal_used,
        "kg_confidence": round(kg_package.get("confidence", 0) if kg_package else 0, 4),
        "concentration": conc_metrics,
        "reflex_strength": round(reflex_strength, 4),
        "learned_weights": {k: round(v, 3) for k, v in lw.items()},
        "learned_onset": round(learned_onset, 4),
        "learned_blend": round(lp.get("rebalance_blend", REBALANCE_BLEND), 4),
        "top_actions": coin_decisions[:10],
    }
    return weights, coin_decisions, decision_meta


def _concentration_metrics(weights: dict[str, float]) -> dict[str, Any]:
    """Compute portfolio concentration features for KG learning."""
    vals = sorted(weights.values(), reverse=True)
    n = len(vals)
    if n == 0:
        return {"max_weight": 0, "top3_share": 0, "top5_share": 0,
                "hhi": 0, "n_above_5pct": 0, "n_above_10pct": 0, "gini": 0}

    max_w = vals[0]
    top3 = sum(vals[:3])
    top5 = sum(vals[:5])
    hhi = sum(v * v for v in vals)
    n_above_5 = sum(1 for v in vals if v > 0.05)
    n_above_10 = sum(1 for v in vals if v > 0.10)

    # Gini coefficient — 0 = perfectly equal, 1 = one coin has everything
    if n > 1 and sum(vals) > 0:
        sorted_asc = sorted(vals)
        cum = 0.0
        gini_sum = 0.0
        for i, v in enumerate(sorted_asc):
            cum += v
            gini_sum += (2 * (i + 1) - n - 1) * v
        gini = gini_sum / (n * sum(vals))
    else:
        gini = 0.0

    return {
        "max_weight": round(max_w, 4),
        "top3_share": round(top3, 4),
        "top5_share": round(top5, 4),
        "hhi": round(hhi, 6),
        "n_above_5pct": n_above_5,
        "n_above_10pct": n_above_10,
        "gini": round(gini, 4),
    }


def _apply_concentration_reflex(weights: dict[str, float],
                                  strength: float,
                                  onset: float | None = None) -> dict[str, float]:
    """Soft concentration reflex: redistribute excess above onset.

    Not a hard clip. For each coin above the onset threshold, a fraction
    (proportional to strength) of the excess is redistributed to coins
    below the threshold. This creates a smooth slope, not a wall.

    strength=0: no effect (reflex disabled)
    strength=0.6: 60% of excess redistributed (default innate level)
    strength=1.0: all excess redistributed (hard clip equivalent)
    """
    if onset is None:
        onset = CONCENTRATION_REFLEX_ONSET
    excess_pool = 0.0
    adjusted = {}

    for cid, w in weights.items():
        if w > onset:
            excess = w - onset
            redistributed = excess * strength
            adjusted[cid] = w - redistributed
            excess_pool += redistributed
        else:
            adjusted[cid] = w

    # Redistribute the excess proportionally to coins below threshold
    if excess_pool > 0:
        below = {cid: w for cid, w in adjusted.items() if w <= onset and w > 0.001}
        below_total = sum(below.values()) or 1.0
        for cid in below:
            adjusted[cid] += excess_pool * (below[cid] / below_total)

    # Renormalize
    total = sum(max(0.0, v) for v in adjusted.values()) or 1.0
    return {k: max(0.0, v) / total for k, v in adjusted.items()}
