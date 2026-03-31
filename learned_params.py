"""
File: learned_params.py
Role: Learn executive scoring weights from decision outcomes. Instead of
      hardcoding the relative importance of trajectory, climate, independence,
      defense, etc., this module learns multipliers per room_tag by correlating
      scoring term contributions with win/loss outcomes.

      Each decision stores per-coin `reasons` (the contribution of each scoring
      term). Each review records whether that decision won or lost. By analyzing
      which terms drove winning vs losing decisions in each room type, we learn
      which signals matter where.

      Also learns: concentration onset, rebalance blend, turnover tolerance.

Depends on: db.py (persistent_state, decisions+reviews)
Used by: executive.py (reads learned weights), dreamer.py (triggers updates)
Writes persistent state: yes (via db.py save_persistent)
Calls LLM: no
"""

from __future__ import annotations

import json
from typing import Any

from db import connect, jload, save_persistent, load_persistent, log_event

# ── Scoring term names that appear in coin_decisions.reasons ──
SCORING_TERMS = [
    "trajectory", "climate", "independence", "defense",
    "contrarian", "cerebellum", "kg_boost", "graph", "longevity_boost",
]

# ── Defaults (v11 values as starting point) ──
DEFAULT_TERM_WEIGHTS = {t: 1.0 for t in SCORING_TERMS}
DEFAULT_EXEC_PARAMS = {
    "concentration_onset": 0.08,
    "rebalance_blend": 0.40,
}

# ── Learning hyperparameters ──
LEARNING_RATE = 0.15          # how fast weights adapt per dream session
MIN_EVIDENCE = 5              # minimum decisions in a room before learning
WEIGHT_FLOOR = 0.15           # no term goes below 15% of its default
WEIGHT_CEILING = 2.5          # no term goes above 250% of its default
ONSET_FLOOR = 0.05            # concentration onset never below 5%
ONSET_CEILING = 0.15          # concentration onset never above 15%
BLEND_FLOOR = 0.20            # rebalance blend never below 20%
BLEND_CEILING = 0.65          # rebalance blend never above 65%

# ── In-memory cache, loaded from DB at startup ──
_learned: dict[str, Any] = {}


def _ensure_loaded() -> None:
    """Load learned params from DB if not cached."""
    global _learned
    if _learned:
        return
    stored = load_persistent("learned_params")
    if stored:
        _learned = stored
    else:
        _learned = {
            "term_weights": {},     # room_tag -> {term: multiplier}
            "exec_params": {},      # room_tag -> {concentration_onset, rebalance_blend}
            "global_params": dict(DEFAULT_EXEC_PARAMS),
            "update_count": 0,
        }


def get_scoring_weights(room_tag: str) -> dict[str, float]:
    """Get learned multipliers for each scoring term in this room type.

    Returns a dict like {"trajectory": 1.2, "independence": 0.4, ...}
    The executive multiplies each raw scoring term by its learned weight.
    """
    _ensure_loaded()
    room_weights = _learned.get("term_weights", {}).get(room_tag, {})
    # Merge with defaults: use learned value if available, else 1.0
    result = dict(DEFAULT_TERM_WEIGHTS)
    for term, mult in room_weights.items():
        if term in result:
            result[term] = mult
    return result


def get_exec_params(room_tag: str) -> dict[str, float]:
    """Get learned executive parameters for this room type.

    Returns {"concentration_onset": float, "rebalance_blend": float}
    """
    _ensure_loaded()
    # Room-specific overrides, falling back to global, then defaults
    global_p = _learned.get("global_params", dict(DEFAULT_EXEC_PARAMS))
    room_p = _learned.get("exec_params", {}).get(room_tag, {})
    result = dict(DEFAULT_EXEC_PARAMS)
    result.update(global_p)
    result.update(room_p)
    return result


def update_from_experience() -> dict[str, Any]:
    """Analyze all decisions+reviews and update learned parameters.

    Called by dreamer during dream sessions. Returns a summary of what changed.

    Algorithm:
    1. For each room_tag with enough evidence:
       a. Compute mean scoring term contributions for wins vs losses
       b. Signal = win_mean - loss_mean for each term
       c. Adjust multiplier: weight *= (1 + lr * clamp(signal, -1, 1))
    2. Learn concentration onset from max_weight vs outcomes
    3. Learn rebalance blend from turnover vs outcomes
    """
    _ensure_loaded()

    with connect() as conn:
        rows = conn.execute(
            "SELECT d.room_json, d.coin_decisions_json, d.notes_json, "
            "       d.mode, r.verdict_json "
            "FROM decisions d "
            "JOIN reviews r ON r.decision_id = d.id "
            "ORDER BY d.id"
        ).fetchall()

    if len(rows) < MIN_EVIDENCE:
        return {"status": "not_enough_data", "n_decisions": len(rows)}

    # ── Group by room_tag ──
    by_room: dict[str, list[dict]] = {}
    for row in rows:
        room = jload(row["room_json"], {})
        tag = room.get("room_tag", "unknown")
        verdict = jload(row["verdict_json"], {})
        coin_decs = jload(row["coin_decisions_json"], [])
        notes = jload(row["notes_json"], {})
        meta = notes.get("decision_meta", {})

        by_room.setdefault(tag, []).append({
            "won": verdict.get("won_vs_equal", False),
            "organism_bps": verdict.get("organism_bps", 0),
            "coin_decisions": coin_decs,
            "turnover": meta.get("turnover", 0),
            "concentration": meta.get("concentration", {}),
            "mode": row["mode"],
        })

    changes = {}

    # ── Learn term weights per room ──
    for tag, decisions in by_room.items():
        if len(decisions) < MIN_EVIDENCE:
            continue

        win_sums = {t: 0.0 for t in SCORING_TERMS}
        loss_sums = {t: 0.0 for t in SCORING_TERMS}
        win_count = 0
        loss_count = 0

        for dec in decisions:
            # Compute mean absolute contribution of each term across top coins
            # (weighted by allocation to reflect what actually drove the portfolio)
            term_means = _compute_term_means(dec["coin_decisions"])

            if dec["won"]:
                for t in SCORING_TERMS:
                    win_sums[t] += term_means.get(t, 0)
                win_count += 1
            else:
                for t in SCORING_TERMS:
                    loss_sums[t] += term_means.get(t, 0)
                loss_count += 1

        if win_count < 2 or loss_count < 2:
            continue  # need both wins and losses to learn

        # Compute signal: which terms are higher in wins than losses
        signals = {}
        for t in SCORING_TERMS:
            win_mean = win_sums[t] / win_count
            loss_mean = loss_sums[t] / loss_count
            # Normalize by the overall mean to get relative signal
            overall_mean = (win_sums[t] + loss_sums[t]) / (win_count + loss_count)
            if overall_mean > 0.001:
                signal = (win_mean - loss_mean) / overall_mean
            else:
                signal = 0.0
            signals[t] = max(-1.0, min(1.0, signal))  # clamp

        # Update weights
        current_weights = _learned.get("term_weights", {}).get(tag, dict(DEFAULT_TERM_WEIGHTS))
        new_weights = {}
        for t in SCORING_TERMS:
            old = current_weights.get(t, 1.0)
            new = old * (1.0 + LEARNING_RATE * signals[t])
            new_weights[t] = round(max(WEIGHT_FLOOR, min(WEIGHT_CEILING, new)), 4)

        _learned.setdefault("term_weights", {})[tag] = new_weights
        changes[tag] = {"signals": {t: round(s, 3) for t, s in signals.items()},
                        "weights": new_weights, "n_decisions": len(decisions)}

    # ── Learn concentration onset per room ──
    for tag, decisions in by_room.items():
        if len(decisions) < MIN_EVIDENCE:
            continue

        # Compare outcomes when max_weight was high vs low
        high_conc_wins = 0
        high_conc_total = 0
        low_conc_wins = 0
        low_conc_total = 0
        median_max = 0.08  # use current onset as threshold

        for dec in decisions:
            max_w = dec["concentration"].get("max_weight", 0)
            if max_w > median_max:
                high_conc_total += 1
                if dec["won"]:
                    high_conc_wins += 1
            else:
                low_conc_total += 1
                if dec["won"]:
                    low_conc_wins += 1

        if high_conc_total >= 2 and low_conc_total >= 2:
            high_rate = high_conc_wins / high_conc_total
            low_rate = low_conc_wins / low_conc_total
            # If concentrated portfolios lose more, lower the onset (tighter)
            # If concentrated portfolios win more, raise the onset (looser)
            direction = high_rate - low_rate  # positive = concentration helps
            current_onset = _learned.get("exec_params", {}).get(
                tag, {}).get("concentration_onset", DEFAULT_EXEC_PARAMS["concentration_onset"])
            new_onset = current_onset + direction * 0.01  # small steps
            new_onset = round(max(ONSET_FLOOR, min(ONSET_CEILING, new_onset)), 4)
            _learned.setdefault("exec_params", {}).setdefault(tag, {})["concentration_onset"] = new_onset

    # ── Learn rebalance blend globally from turnover vs outcomes ──
    all_decisions = [d for decs in by_room.values() for d in decs]
    if len(all_decisions) >= MIN_EVIDENCE:
        high_turn_wins = sum(1 for d in all_decisions if d["turnover"] > 0.5 and d["won"])
        high_turn_total = sum(1 for d in all_decisions if d["turnover"] > 0.5)
        low_turn_wins = sum(1 for d in all_decisions if d["turnover"] <= 0.5 and d["won"])
        low_turn_total = sum(1 for d in all_decisions if d["turnover"] <= 0.5)

        if high_turn_total >= 3 and low_turn_total >= 3:
            high_rate = high_turn_wins / high_turn_total
            low_rate = low_turn_wins / low_turn_total
            direction = high_rate - low_rate  # positive = high turnover helps
            current_blend = _learned.get("global_params", {}).get(
                "rebalance_blend", DEFAULT_EXEC_PARAMS["rebalance_blend"])
            new_blend = current_blend + direction * 0.03  # moderate steps
            new_blend = round(max(BLEND_FLOOR, min(BLEND_CEILING, new_blend)), 4)
            _learned.setdefault("global_params", {})["rebalance_blend"] = new_blend
            changes["_rebalance_blend"] = {
                "old": current_blend, "new": new_blend,
                "high_turn_winrate": round(high_rate, 3),
                "low_turn_winrate": round(low_rate, 3),
            }

    # ── Persist ──
    _learned["update_count"] = _learned.get("update_count", 0) + 1
    save_persistent("learned_params", _learned)

    log_event("learned_params", "Updated scoring weights from experience",
              {"rooms_updated": list(changes.keys()),
               "update_count": _learned["update_count"]})

    return changes


def _compute_term_means(coin_decisions: list[dict]) -> dict[str, float]:
    """Compute weight-adjusted mean of each scoring term across coin decisions.

    Coins with higher target_weight contribute more — they're the ones
    that actually drove the portfolio outcome.
    """
    if not coin_decisions:
        return {}

    weighted_sums = {t: 0.0 for t in SCORING_TERMS}
    total_weight = 0.0

    for cd in coin_decisions:
        w = cd.get("target_weight", 0)
        if w < 0.001:
            continue  # ignore near-zero positions
        reasons = cd.get("reasons", {})
        for t in SCORING_TERMS:
            # Use absolute value — we care about magnitude of influence,
            # not direction (a large negative cerebellum that was overridden
            # still tells us something)
            weighted_sums[t] += abs(reasons.get(t, 0)) * w
        total_weight += w

    if total_weight < 0.01:
        return {}

    return {t: weighted_sums[t] / total_weight for t in SCORING_TERMS}


def get_summary() -> dict[str, Any]:
    """Return current learned state for biopsy/debugging."""
    _ensure_loaded()
    return {
        "term_weights": _learned.get("term_weights", {}),
        "exec_params": _learned.get("exec_params", {}),
        "global_params": _learned.get("global_params", dict(DEFAULT_EXEC_PARAMS)),
        "update_count": _learned.get("update_count", 0),
    }


def reset() -> None:
    """Reset all learned parameters to defaults. For testing."""
    global _learned
    _learned = {
        "term_weights": {},
        "exec_params": {},
        "global_params": dict(DEFAULT_EXEC_PARAMS),
        "update_count": 0,
    }
    save_persistent("learned_params", _learned)
