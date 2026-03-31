"""
File: dreamer.py
Role: Deep offline KG reflection and consolidation. Runs during quiet periods.
      1. Consolidation: link similar moments, merge redundant edges
      2. Contradiction: examine divergent outcomes, adjust channel weights
      3. Theory formation: crystallize recurring patterns into testable theories
      4. Relationship refinement: strengthen/decay channels based on outcomes
      5. Router learning: update routing maps from traversal effectiveness
      6. Epoch consolidation: compress old memories into summaries
      LLM-assisted when available (dream-time cognition).
Depends on: json, time, traceback, collections, config.py, kg.py, llm.py, db.py
Used by: runtime.py
Writes persistent state: yes (via kg.py)
Calls LLM: optionally (via llm.py dream_cognition)
"""

from __future__ import annotations

import json
import time
import traceback
from collections import Counter
from typing import Any

from config import EPOCH_SIZE, MIN_EPOCH_AGE, THEORY_MIN_EVIDENCE, THEORY_PRUNE_RATIO
from db import connect, jdump, jload, log_event, tx
import kg
import llm
import learned_params

DREAM_EVERY_BARS = 12  # dream every N bars
MIN_MOMENTS_FOR_DREAM = 5

dream_stats = {
    "sessions": 0, "consolidations": 0, "contradictions": 0,
    "decays": 0, "theories_formed": 0, "theories_pruned": 0,
    "epoch_consolidations": 0, "router_updates": 0,
    "llm_assists": 0, "last_dream_bar": 0,
}
dream_log: list[dict] = []


def maybe_dream(bar_count: int) -> bool:
    """Check if it's time to dream."""
    if bar_count - dream_stats["last_dream_bar"] < DREAM_EVERY_BARS:
        return False
    stats = kg.get_stats()
    if stats["moments"] < MIN_MOMENTS_FOR_DREAM:
        return False
    try:
        _run_dream_session(bar_count)
        dream_stats["sessions"] += 1
        dream_stats["last_dream_bar"] = bar_count
        log_event("dream", f"Dream session #{dream_stats['sessions']} complete",
                  {"bar": bar_count, "stats": dict(dream_stats)})
        return True
    except Exception as e:
        traceback.print_exc()
        log_event("dream_error", f"Dream failed: {e}", {"bar": bar_count})
        return False


def _run_dream_session(bar_count: int) -> None:
    """Run all dream cycles."""
    _dream_consolidation(bar_count)
    _dream_contradiction(bar_count)
    _dream_decay(bar_count)
    _dream_router_feedback(bar_count)
    _dream_epoch_consolidation(bar_count)
    _dream_theory_formation(bar_count)
    _dream_concentration_theories(bar_count)
    _dream_theory_pruning(bar_count)
    # Learn scoring weights from experience — the system discovers which
    # terms matter in which rooms by correlating with win/loss outcomes
    try:
        changes = learned_params.update_from_experience()
        if changes and changes.get("status") != "not_enough_data":
            dream_log.append({"bar": bar_count, "type": "param_learning",
                              "rooms": list(changes.keys())})
    except Exception:
        import traceback; traceback.print_exc()


def _dream_consolidation(bar_count: int) -> None:
    """Find similar moments not yet linked. Create similarity edges."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, embedding_json, meta_json FROM nodes WHERE kind='moment' "
            "AND embedding_json IS NOT NULL ORDER BY ts DESC LIMIT 30"
        ).fetchall()

    if len(rows) < 2:
        return

    from vectors import embedding_from_json, cosine_similarity

    moments = []
    for r in rows:
        emb = embedding_from_json(r["embedding_json"])
        if emb is not None:
            moments.append((int(r["id"]), emb, jload(r["meta_json"], {})))

    linked = 0
    for i in range(len(moments)):
        for j in range(i + 1, len(moments)):
            mid_i, emb_i, meta_i = moments[i]
            mid_j, emb_j, meta_j = moments[j]
            sim = cosine_similarity(emb_i, emb_j)
            if sim > 0.7:
                # Check if not already linked
                existing = kg.get_edge_channels(mid_i, mid_j)
                if "correlation" not in existing:
                    kg.add_edge(mid_i, mid_j, "correlation", sim, confidence=sim)
                    kg.update_router(mid_i, "similar_moment", mid_j, 0.2)
                    kg.update_router(mid_j, "similar_moment", mid_i, 0.2)
                    linked += 1
            if linked >= 8:
                break
        if linked >= 8:
            break

    dream_stats["consolidations"] += linked
    if linked:
        dream_log.append({"bar": bar_count, "type": "consolidation", "linked": linked})


def _dream_contradiction(bar_count: int) -> None:
    """Find similar moments with different outcomes. Adjust channel weights."""
    with connect() as conn:
        # Get recent decisions with reviews
        rows = conn.execute(
            """SELECT d.id, d.room_json, d.allocation_json, d.mode,
                      r.organism_return, r.equal_return, r.verdict_json
               FROM decisions d
               JOIN reviews r ON r.decision_id = d.id
               ORDER BY d.ts DESC LIMIT 30"""
        ).fetchall()

    if len(rows) < 2:
        return

    decisions = []
    for r in rows:
        decisions.append({
            "id": r["id"],
            "room": jload(r["room_json"], {}),
            "mode": r["mode"],
            "org_ret": float(r["organism_return"]),
            "eq_ret": float(r["equal_return"]),
            "verdict": jload(r["verdict_json"], {}),
        })

    contradictions = 0
    for i in range(len(decisions)):
        for j in range(i + 1, len(decisions)):
            di, dj = decisions[i], decisions[j]
            # Same room tag but opposite outcomes
            if (di["room"].get("room_tag") == dj["room"].get("room_tag")
                    and di["verdict"].get("won_vs_equal") != dj["verdict"].get("won_vs_equal")):
                contradictions += 1
                # Examine what differed — store as theory candidate
                if contradictions <= 3:
                    desc = (f"Room '{di['room'].get('room_tag')}': "
                            f"mode {di['mode']} {'won' if di['verdict'].get('won_vs_equal') else 'lost'} "
                            f"vs mode {dj['mode']} {'won' if dj['verdict'].get('won_vs_equal') else 'lost'}")
                    dream_log.append({"bar": bar_count, "type": "contradiction", "desc": desc})
        if contradictions >= 5:
            break

    dream_stats["contradictions"] += contradictions


def _dream_decay(bar_count: int) -> None:
    """Weaken old router entries and edge weights."""
    touched = kg.decay_all_routers()
    dream_stats["decays"] += touched
    if touched:
        dream_log.append({"bar": bar_count, "type": "decay", "routers_touched": touched})


def _dream_router_feedback(bar_count: int) -> None:
    """Update router usefulness from review outcomes."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT d.id, r.organism_return, r.equal_return, r.verdict_json
               FROM decisions d
               JOIN reviews r ON r.decision_id = d.id
               ORDER BY d.ts DESC LIMIT 15"""
        ).fetchall()

    updates = 0
    for r in rows:
        verdict = jload(r["verdict_json"], {})
        won = verdict.get("won_vs_equal", False)
        delta = 0.15 if won else -0.1
        # Find the decision node and update its usefulness
        with connect() as conn:
            dnode = conn.execute(
                "SELECT id FROM nodes WHERE kind='decision' AND key_text=?",
                (f"decision:{r['id']}",)
            ).fetchone()
        if dnode:
            kg.update_usefulness(int(dnode["id"]), delta)
            updates += 1

    dream_stats["router_updates"] += updates
    if updates:
        dream_log.append({"bar": bar_count, "type": "router_feedback", "updated": updates})


def _dream_epoch_consolidation(bar_count: int) -> None:
    """Compress old memories into epoch summaries."""
    with connect() as conn:
        total_bars = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]

    if total_bars < EPOCH_SIZE + MIN_EPOCH_AGE:
        return

    consolidated = 0
    oldest_eligible = total_bars - MIN_EPOCH_AGE
    epoch_start = 0

    while epoch_start + EPOCH_SIZE <= oldest_eligible and consolidated < 3:
        epoch_end = epoch_start + EPOCH_SIZE

        with connect() as conn:
            existing = conn.execute(
                "SELECT id FROM epoch_summaries WHERE bar_start=? AND bar_end=?",
                (epoch_start, epoch_end),
            ).fetchone()
        if existing:
            epoch_start = epoch_end
            continue

        # Build summary from decisions in this range
        with connect() as conn:
            decisions = conn.execute(
                "SELECT * FROM decisions WHERE id >= ? AND id < ? ORDER BY id",
                (epoch_start, epoch_end),
            ).fetchall()
            reviews = conn.execute(
                "SELECT r.*, d.mode, d.room_json FROM reviews r "
                "JOIN decisions d ON r.decision_id = d.id "
                "WHERE d.id >= ? AND d.id < ?",
                (epoch_start, epoch_end),
            ).fetchall()

        if not decisions:
            epoch_start = epoch_end
            continue

        rooms = Counter()
        modes = Counter()
        for d in decisions:
            room = jload(d["room_json"], {})
            rooms[room.get("room_tag", "?")] += 1
            modes[d["mode"]] += 1

        dominant_room = rooms.most_common(1)[0][0] if rooms else "?"
        win_rate = sum(1 for r in reviews if jload(r["verdict_json"], {}).get("won_vs_equal")) / max(1, len(reviews))

        summary = f"Bars {epoch_start}-{epoch_end}: {len(decisions)} decisions, {dominant_room} dominant, {win_rate:.0%} win rate"

        with tx() as conn:
            conn.execute(
                "INSERT INTO epoch_summaries (ts, bar_start, bar_end, dominant_room, summary, strategy_json, meta_json) VALUES (?,?,?,?,?,?,?)",
                (time.time(), epoch_start, epoch_end, dominant_room, summary,
                 jdump({"modes": dict(modes), "rooms": dict(rooms)}),
                 jdump({"win_rate": win_rate, "n_decisions": len(decisions), "n_reviews": len(reviews)})),
            )

        consolidated += 1
        epoch_start = epoch_end

    dream_stats["epoch_consolidations"] += consolidated
    if consolidated:
        dream_log.append({"bar": bar_count, "type": "epoch", "epochs": consolidated})


def _dream_theory_formation(bar_count: int) -> None:
    """Form new theories from recurring patterns in outcomes.
    Optionally uses LLM for synthesis."""

    # Gather evidence: which room_tags consistently led to wins/losses
    with connect() as conn:
        rows = conn.execute(
            """SELECT d.room_json, d.mode, r.verdict_json, r.organism_return, r.equal_return
               FROM reviews r JOIN decisions d ON r.decision_id = d.id
               ORDER BY r.ts DESC LIMIT 50"""
        ).fetchall()

    if len(rows) < 8:
        return

    # Aggregate by room_tag + mode
    patterns: dict[str, dict] = {}
    for r in rows:
        room = jload(r["room_json"], {})
        tag = room.get("room_tag", "?")
        mode = r["mode"]
        key = f"{tag}:{mode}"
        if key not in patterns:
            patterns[key] = {"wins": 0, "losses": 0, "total_alpha": 0.0, "count": 0}
        verdict = jload(r["verdict_json"], {})
        if verdict.get("won_vs_equal"):
            patterns[key]["wins"] += 1
        else:
            patterns[key]["losses"] += 1
        patterns[key]["total_alpha"] += float(r["organism_return"]) - float(r["equal_return"])
        patterns[key]["count"] += 1

    # Form theories from strong patterns
    formed = 0
    existing_theories = {t["description"] for t in kg.get_active_theories()}

    for key, data in patterns.items():
        if data["count"] < 4:
            continue
        win_rate = data["wins"] / data["count"]
        tag, mode = key.split(":", 1)

        if win_rate > 0.7 and data["total_alpha"] > 0:
            desc = f"In {tag} rooms, mode '{mode}' tends to outperform ({win_rate:.0%} win rate over {data['count']} decisions)"
            if desc not in existing_theories:
                kg.store_theory(desc, {"room_tag": tag}, f"prefer_mode_{mode}",
                               confidence=win_rate, source="dreamer")
                formed += 1
        elif win_rate < 0.3 and data["total_alpha"] < 0:
            desc = f"In {tag} rooms, mode '{mode}' tends to underperform ({win_rate:.0%} win rate over {data['count']} decisions)"
            if desc not in existing_theories:
                kg.store_theory(desc, {"room_tag": tag}, f"avoid_mode_{mode}",
                               confidence=1.0 - win_rate, source="dreamer")
                formed += 1

        if formed >= 3:
            break

    # ── LLM-assisted synthesis (optional) ──
    if formed == 0 and len(patterns) >= 3:
        _llm_theory_synthesis(bar_count, patterns)

    dream_stats["theories_formed"] += formed
    if formed:
        dream_log.append({"bar": bar_count, "type": "theory_formed", "count": formed})


def _llm_theory_synthesis(bar_count: int, patterns: dict) -> None:
    """Ask the LLM to find deeper patterns during dream time."""
    text = "Observed room-mode outcome patterns:\n"
    for key, data in sorted(patterns.items(), key=lambda x: x[1]["count"], reverse=True)[:8]:
        win_rate = data["wins"] / max(1, data["count"])
        avg_alpha = data["total_alpha"] / max(1, data["count"])
        text += f"  {key}: {data['count']} decisions, {win_rate:.0%} win rate, avg alpha {avg_alpha*10000:.1f}bps\n"

    resp = llm.dream_cognition(text, "Do you see a unifying principle or pattern?")
    if resp and ("[[THEORY]]" in resp or "THEORY:" in resp):
        import re
        theory_match = re.search(r'\[\[THEORY\]\](.*?)\[\[/THEORY\]\]', resp, re.DOTALL)
        conf_match = re.search(r'\[\[CONFIDENCE\]\](.*?)\[\[/CONFIDENCE\]\]', resp, re.DOTALL)
        if not theory_match:
            # Fallback to old-style
            theory_match = re.search(r'THEORY:\s*(.+)', resp)
            conf_match = re.search(r'CONFIDENCE:\s*([0-9.]+)', resp)
        if theory_match:
            desc = f"[LLM] {theory_match.group(1).strip()[:200]}"
            conf = 0.4
            if conf_match:
                try:
                    conf = float(conf_match.group(1).strip())
                except Exception:
                    pass
            kg.store_theory(desc, {"source": "llm_synthesis"}, "llm_insight",
                           confidence=conf, source="llm_dream")
            dream_stats["theories_formed"] += 1
            dream_stats["llm_assists"] += 1
            dream_log.append({"bar": bar_count, "type": "llm_synthesis", "desc": desc[:80]})


def _dream_concentration_theories(bar_count: int) -> None:
    """Learn about concentration from outcomes.

    Examines decisions with their concentration metrics and review outcomes.
    Forms theories like:
    - "High concentration (max_weight > 0.20) in flat_room loses 70% of the time"
    - "Moderate concentration (HHI 0.05-0.08) in storm room wins 80%"

    These theories flow into the executive as modulation of the innate
    concentration reflex — strengthening or weakening it per regime.
    """
    with connect() as conn:
        rows = conn.execute(
            """SELECT d.id, d.room_json, d.notes_json, d.mode,
                      r.organism_return, r.equal_return, r.verdict_json
               FROM reviews r JOIN decisions d ON r.decision_id = d.id
               ORDER BY r.ts DESC LIMIT 50"""
        ).fetchall()

    if len(rows) < 6:
        return

    # Bucket decisions by concentration level + room tag
    buckets: dict[str, dict] = {}
    for r in rows:
        notes = jload(r["notes_json"], {})
        dm = notes.get("decision_meta", {})
        conc = dm.get("concentration", {})
        max_w = conc.get("max_weight", 0)
        room = jload(r["room_json"], {})
        tag = room.get("room_tag", "?")
        verdict = jload(r["verdict_json"], {})

        # Classify concentration level
        if max_w > 0.20:
            level = "high"
        elif max_w > 0.10:
            level = "moderate"
        else:
            level = "low"

        key = f"{tag}:{level}"
        if key not in buckets:
            buckets[key] = {"wins": 0, "losses": 0, "total_alpha": 0.0, "count": 0,
                            "avg_max_weight": 0.0, "avg_hhi": 0.0}
        if verdict.get("won_vs_equal"):
            buckets[key]["wins"] += 1
        else:
            buckets[key]["losses"] += 1
        buckets[key]["total_alpha"] += float(r["organism_return"]) - float(r["equal_return"])
        buckets[key]["count"] += 1
        buckets[key]["avg_max_weight"] += max_w
        buckets[key]["avg_hhi"] += conc.get("hhi", 0)

    # Form theories from strong patterns
    formed = 0
    existing = {t["description"] for t in kg.get_active_theories()}

    for key, data in buckets.items():
        if data["count"] < 3:
            continue
        tag, level = key.rsplit(":", 1)
        win_rate = data["wins"] / data["count"]
        avg_mw = data["avg_max_weight"] / data["count"]
        avg_alpha = data["total_alpha"] / data["count"]

        if level == "high" and win_rate < 0.35 and avg_alpha < 0:
            desc = (f"High concentration (avg max_weight {avg_mw:.0%}) in {tag} rooms "
                    f"underperforms ({win_rate:.0%} win rate, {avg_alpha*10000:.1f}bps avg alpha "
                    f"over {data['count']} decisions)")
            if desc not in existing:
                kg.store_theory(desc,
                               {"room_tag": tag, "concentration_regime": "high"},
                               "concentration_hurts",
                               confidence=min(0.9, 1.0 - win_rate),
                               source="dreamer")
                formed += 1

        elif level == "high" and win_rate > 0.65 and avg_alpha > 0:
            desc = (f"High concentration (avg max_weight {avg_mw:.0%}) in {tag} rooms "
                    f"outperforms ({win_rate:.0%} win rate, {avg_alpha*10000:.1f}bps avg alpha "
                    f"over {data['count']} decisions)")
            if desc not in existing:
                kg.store_theory(desc,
                               {"room_tag": tag, "concentration_regime": "high"},
                               "concentration_helps",
                               confidence=win_rate,
                               source="dreamer")
                formed += 1

        elif level == "low" and win_rate > 0.6 and avg_alpha > 0:
            desc = (f"Diversified portfolios (avg max_weight {avg_mw:.0%}) in {tag} rooms "
                    f"outperform ({win_rate:.0%} win rate over {data['count']} decisions)")
            if desc not in existing:
                kg.store_theory(desc,
                               {"room_tag": tag, "concentration_regime": "low"},
                               "concentration_hurts",  # implies high concentration hurts
                               confidence=win_rate,
                               source="dreamer")
                formed += 1

        if formed >= 2:
            break

    if formed:
        dream_stats["theories_formed"] += formed
        dream_log.append({"bar": bar_count, "type": "concentration_theory", "count": formed})


def _dream_theory_pruning(bar_count: int) -> None:
    """Prune theories that have been tested and failed."""
    pruned = kg.prune_theories(min_evidence=THEORY_MIN_EVIDENCE, min_ratio=THEORY_PRUNE_RATIO)
    dream_stats["theories_pruned"] += pruned
    if pruned:
        dream_log.append({"bar": bar_count, "type": "theory_pruned", "count": pruned})


def get_dream_stats() -> dict:
    return {"stats": dict(dream_stats), "recent_log": dream_log[-15:]}
