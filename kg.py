"""
File: kg.py
Role: Deep knowledge graph: multi-channel edges, adaptive routers, theories,
      vector-based similarity search, multi-step reasoning queries.
Depends on: time, json, numpy, db.py, vectors.py, config.py
Used by: runtime.py, executive.py, llm.py, dreamer.py, biopsy.py
Writes persistent state: yes
Calls LLM: no
Must preserve:
- each coin is a first-class node
- edges carry multiple independent weighted channels
- routers learn which traversals are useful
- theories are testable and prunable
- multi-step queries return structured reasoning packages
"""

from __future__ import annotations

import time
import json
from typing import Any

import numpy as np

from db import connect, jdump, jload, tx
from vectors import (
    compute_market_fingerprint, cosine_similarity, embedding_from_json,
    embedding_to_json, find_similar,
)
from config import (
    DECAY_RATE, EDGE_CHANNELS, ROUTER_MAX_ENTRIES,
    SIMILARITY_THRESHOLD, VECTOR_MATCH_LIMIT,
)


# ══════════════════════════════════════════════════
# ANCHORS — persistent identity nodes
# ══════════════════════════════════════════════════

ANCHORS = [
    ("soul", "soul", "Soul"),
    ("constitution", "constitution", "Constitution"),
    ("observer", "observer", "Observer"),
    ("critic", "critic", "Critic"),
    ("portfolio_self", "portfolio_self", "Portfolio Self"),
    ("benchmark_arbiter", "benchmark_arbiter", "Benchmark Arbiter"),
]


def init_kg() -> None:
    with tx() as conn:
        for kind, key_text, label in ANCHORS:
            existing = conn.execute(
                "SELECT id FROM nodes WHERE kind=? AND key_text=?", (kind, key_text)
            ).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO nodes (ts, kind, key_text, label, meta_json) VALUES (?,?,?,?,?)",
                    (time.time(), kind, key_text, label, jdump({})),
                )


# ══════════════════════════════════════════════════
# NODE OPERATIONS
# ══════════════════════════════════════════════════

def _get_node_id(conn, kind: str, key_text: str,
                  label: str | None = None, meta: dict | None = None,
                  embedding: np.ndarray | None = None) -> int:
    row = conn.execute(
        "SELECT id FROM nodes WHERE kind=? AND key_text=?", (kind, key_text)
    ).fetchone()
    if row:
        return int(row["id"])
    emb_json = embedding_to_json(embedding) if embedding is not None else None
    cur = conn.execute(
        "INSERT INTO nodes (ts, kind, key_text, label, embedding_json, meta_json) VALUES (?,?,?,?,?,?)",
        (time.time(), kind, key_text, label or key_text,
         emb_json, jdump(meta or {})),
    )
    return int(cur.lastrowid)


def upsert_coin_nodes(legends: list[dict[str, Any]]) -> list[int]:
    ids = []
    with tx() as conn:
        for lg in legends:
            nid = _get_node_id(conn, "coin", lg["coin_id"], lg["symbol"], lg)
            conn.execute(
                "UPDATE nodes SET ts=?, label=?, meta_json=? WHERE id=?",
                (time.time(), lg["symbol"], jdump(lg), nid),
            )
            ids.append(nid)
    return ids


def create_moment(room: dict[str, Any], legends: list[dict[str, Any]],
                   source: str, embedding: np.ndarray | None = None,
                   bar_id: int | None = None) -> int:
    """Create a moment node — a snapshot of market state with embedding."""
    key = f"moment:{int(time.time()*1000)}"
    meta = {
        "room": room, "source": source, "bar_id": bar_id,
        "n_legends": len(legends),
        "top_coins": [lg["coin_id"] for lg in legends[:5]],
    }
    with tx() as conn:
        emb_json = embedding_to_json(embedding) if embedding is not None else None
        cur = conn.execute(
            "INSERT INTO nodes (ts, kind, key_text, label, embedding_json, meta_json) VALUES (?,?,?,?,?,?)",
            (time.time(), "moment", key, f"Moment {room.get('room_tag', '?')}",
             emb_json, jdump(meta)),
        )
        mid = int(cur.lastrowid)
        # Link to observer
        observer = _get_node_id(conn, "observer", "observer", "Observer")
        conn.execute(
            "INSERT INTO edges (ts, from_id, to_id, channel, weight, meta_json) VALUES (?,?,?,?,?,?)",
            (time.time(), observer, mid, "observed", 1.0, jdump({})),
        )
        # Link all coins with multi-channel edges
        for lg in legends:
            cid = _get_node_id(conn, "coin", lg["coin_id"], lg["symbol"], lg)
            _upsert_edge(conn, mid, cid, "semantic", 0.3,
                         meta={"role": lg.get("role", "participant")})
            if lg.get("medium_momentum", 0) != 0:
                _upsert_edge(conn, mid, cid, "momentum_agree",
                             min(1.0, abs(lg["medium_momentum"]) * 8),
                             meta={"direction": "up" if lg["medium_momentum"] > 0 else "down"})
    return mid


def create_observation(room: dict[str, Any], legends: list[dict[str, Any]],
                        source: str) -> int:
    """Backward-compatible observation creation."""
    return create_moment(room, legends, source)


# ══════════════════════════════════════════════════
# MULTI-CHANNEL EDGE OPERATIONS
# ══════════════════════════════════════════════════

def _upsert_edge(conn, from_id: int, to_id: int, channel: str,
                  weight: float, confidence: float = 0.5,
                  meta: dict | None = None) -> int:
    """Insert or update an edge. If edge exists on same channel, blend weights."""
    existing = conn.execute(
        "SELECT id, weight, confidence FROM edges WHERE from_id=? AND to_id=? AND channel=?",
        (from_id, to_id, channel),
    ).fetchone()
    if existing:
        # Exponential moving average blend
        new_w = existing["weight"] * 0.6 + weight * 0.4
        new_c = existing["confidence"] * 0.7 + confidence * 0.3
        conn.execute(
            "UPDATE edges SET ts=?, weight=?, confidence=?, meta_json=? WHERE id=?",
            (time.time(), new_w, new_c, jdump(meta or {}), existing["id"]),
        )
        return int(existing["id"])
    cur = conn.execute(
        "INSERT INTO edges (ts, from_id, to_id, channel, weight, confidence, meta_json) VALUES (?,?,?,?,?,?,?)",
        (time.time(), from_id, to_id, channel, weight, confidence, jdump(meta or {})),
    )
    return int(cur.lastrowid)


def add_edge(from_id: int, to_id: int, channel: str, weight: float,
             confidence: float = 0.5, meta: dict | None = None) -> int:
    with tx() as conn:
        return _upsert_edge(conn, from_id, to_id, channel, weight, confidence, meta)


def get_edges(node_id: int, direction: str = "both",
              channel: str | None = None) -> list[dict[str, Any]]:
    """Get edges for a node, optionally filtered by direction and channel."""
    with connect() as conn:
        conditions = []
        params = []
        if direction == "out":
            conditions.append("from_id=?")
            params.append(node_id)
        elif direction == "in":
            conditions.append("to_id=?")
            params.append(node_id)
        else:
            conditions.append("(from_id=? OR to_id=?)")
            params.extend([node_id, node_id])
        if channel:
            conditions.append("channel=?")
            params.append(channel)
        where = " AND ".join(conditions)
        rows = conn.execute(
            f"SELECT * FROM edges WHERE {where} ORDER BY weight DESC LIMIT 100",
            params,
        ).fetchall()
    return [
        {"id": r["id"], "from": r["from_id"], "to": r["to_id"],
         "channel": r["channel"], "weight": float(r["weight"]),
         "confidence": float(r["confidence"]),
         "meta": jload(r["meta_json"], {})}
        for r in rows
    ]


def get_edge_channels(from_id: int, to_id: int) -> dict[str, dict[str, float]]:
    """Get all channels between two nodes."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT channel, weight, confidence FROM edges WHERE from_id=? AND to_id=?",
            (from_id, to_id),
        ).fetchall()
    return {r["channel"]: {"weight": float(r["weight"]), "confidence": float(r["confidence"])} for r in rows}


# ══════════════════════════════════════════════════
# ROUTER OPERATIONS
# ══════════════════════════════════════════════════

def get_router(node_id: int) -> dict[str, list[dict]]:
    with connect() as conn:
        row = conn.execute("SELECT router_json FROM nodes WHERE id=?", (node_id,)).fetchone()
    if row and row["router_json"]:
        return jload(row["router_json"], {})
    return {}


def update_router(node_id: int, query_type: str, target_id: int,
                   weight_delta: float) -> None:
    """Update a node's router: given query_type, how useful is target_id?"""
    router = get_router(node_id)
    key = query_type
    if key not in router:
        router[key] = []

    found = False
    for entry in router[key]:
        if entry.get("target_id") == target_id:
            entry["weight"] = max(0.01, min(5.0, entry["weight"] + weight_delta))
            found = True
            break

    if not found and len(router[key]) < ROUTER_MAX_ENTRIES:
        router[key].append({
            "target_id": target_id,
            "weight": max(0.1, 0.5 + weight_delta),
        })

    # Prune to limit
    if len(router[key]) > ROUTER_MAX_ENTRIES:
        router[key].sort(key=lambda e: e["weight"], reverse=True)
        router[key] = router[key][:ROUTER_MAX_ENTRIES]

    with tx() as conn:
        conn.execute(
            "UPDATE nodes SET router_json=?, traversal_count=traversal_count+1 WHERE id=?",
            (jdump(router), node_id),
        )


def follow_router(node_id: int, query_type: str, limit: int = 5) -> list[dict]:
    """Follow a node's router for a given query type."""
    router = get_router(node_id)
    entries = router.get(query_type, [])
    entries.sort(key=lambda e: e["weight"], reverse=True)
    return entries[:limit]


def update_usefulness(node_id: int, delta: float) -> None:
    with tx() as conn:
        conn.execute(
            "UPDATE nodes SET usefulness=usefulness+? WHERE id=?", (delta, node_id),
        )


def decay_all_routers() -> int:
    """Apply weight decay to all router entries. Returns count of nodes touched."""
    touched = 0
    with tx() as conn:
        rows = conn.execute("SELECT id, router_json FROM nodes WHERE router_json != '{}'").fetchall()
        for row in rows:
            router = jload(row["router_json"], {})
            if not router:
                continue
            changed = False
            for key in list(router.keys()):
                new_entries = []
                for entry in router[key]:
                    old_w = entry["weight"]
                    entry["weight"] = max(0.01, old_w * DECAY_RATE)
                    if entry["weight"] != old_w:
                        changed = True
                    if entry["weight"] > 0.02:
                        new_entries.append(entry)
                router[key] = new_entries
                if not router[key]:
                    del router[key]
                    changed = True
            if changed:
                conn.execute(
                    "UPDATE nodes SET router_json=? WHERE id=?",
                    (jdump(router), row["id"]),
                )
                touched += 1
    return touched


# ══════════════════════════════════════════════════
# VECTOR-BASED SIMILARITY SEARCH
# ══════════════════════════════════════════════════

def find_similar_moments(embedding: np.ndarray, top_k: int = None,
                          threshold: float = None,
                          exclude_ids: set | None = None) -> list[tuple[int, float]]:
    """Find moments most similar to the given embedding via vector search."""
    k = top_k or VECTOR_MATCH_LIMIT
    thresh = threshold or SIMILARITY_THRESHOLD
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, embedding_json FROM nodes WHERE kind='moment' AND embedding_json IS NOT NULL"
        ).fetchall()
    candidates = []
    for r in rows:
        nid = int(r["id"])
        if exclude_ids and nid in exclude_ids:
            continue
        emb = embedding_from_json(r["embedding_json"])
        if emb is not None:
            candidates.append((nid, emb))
    return find_similar(embedding, candidates, top_k=k, threshold=thresh)


# ══════════════════════════════════════════════════
# MULTI-STEP REASONING QUERY
# ══════════════════════════════════════════════════

def multi_step_query(current_embedding: np.ndarray,
                      current_room: dict[str, Any],
                      net_signals: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute the full multi-step KG reasoning pipeline.

    Stage 1: Vector search → find N most similar past moments
    Stage 2: Router-guided traversal → what decisions followed those moments
    Stage 3: Outcome edges → which decisions produced alpha
    Stage 4: Back-trace → what pattern connected winning decisions
    Stage 5: Synthesize → allocation signal with confidence

    Returns a structured reasoning package for the executive (or LLM fovea).
    """
    package = {
        "similar_moments": [],
        "decision_chains": [],
        "winning_patterns": [],
        "theories_applied": [],
        "allocation_signal": {},
        "confidence": 0.0,
        "query_depth": 0,
    }

    # ── Stage 1: Vector search ──
    similar = find_similar_moments(current_embedding)
    if not similar:
        return package

    package["similar_moments"] = [
        {"node_id": nid, "similarity": round(sim, 4)} for nid, sim in similar
    ]

    # ── Stage 2: Follow decision chains from similar moments ──
    chains = []
    with connect() as conn:
        for nid, sim in similar[:6]:
            # Find decisions linked to this moment
            decision_edges = conn.execute(
                "SELECT e.to_id, e.weight, d.allocation_json, d.notes_json, d.foveal_used, d.kg_confidence "
                "FROM edges e JOIN decisions d ON e.to_id = d.id "
                "WHERE e.from_id=? AND e.channel IN ('outcome_chain','policy','semantic') "
                "ORDER BY e.weight DESC LIMIT 3",
                (nid,),
            ).fetchall()

            # Also check if there are decisions that reference this moment via node linkage
            if not decision_edges:
                # Look for decision nodes connected in the graph
                dec_nodes = conn.execute(
                    "SELECT e.to_id FROM edges e JOIN nodes n ON e.to_id=n.id "
                    "WHERE e.from_id=? AND n.kind='decision' LIMIT 3",
                    (nid,),
                ).fetchall()
                for dn in dec_nodes:
                    did = dn["to_id"]
                    dec_row = conn.execute("SELECT * FROM decisions WHERE id=?", (did,)).fetchone()
                    if dec_row:
                        decision_edges = [{"to_id": did, "weight": sim,
                                           "allocation_json": dec_row["allocation_json"],
                                           "notes_json": dec_row["notes_json"],
                                           "foveal_used": dec_row["foveal_used"],
                                           "kg_confidence": dec_row["kg_confidence"]}]

            for de in decision_edges:
                did = de["to_id"] if hasattr(de, "__getitem__") and not isinstance(de, dict) else (de.get("to_id") if isinstance(de, dict) else int(de["to_id"]))
                alloc = jload(de["allocation_json"] if not isinstance(de, dict) else de.get("allocation_json", "{}"), {})
                notes = jload(de["notes_json"] if not isinstance(de, dict) else de.get("notes_json", "{}"), {})

                # Find review for this decision
                review = conn.execute(
                    "SELECT * FROM reviews WHERE decision_id=? ORDER BY id DESC LIMIT 1",
                    (did,),
                ).fetchone()
                chain = {
                    "moment_id": nid, "similarity": round(sim, 4),
                    "decision_id": did, "allocation": alloc,
                    "mode": notes.get("mode", "?"),
                    "organism_return": None, "equal_return": None,
                    "verdict": None,
                }
                if review:
                    chain["organism_return"] = float(review["organism_return"])
                    chain["equal_return"] = float(review["equal_return"])
                    verdict = jload(review["verdict_json"], {})
                    chain["verdict"] = verdict
                    chain["won"] = verdict.get("won_vs_equal", False)
                chains.append(chain)

    package["decision_chains"] = chains

    # ── Stage 3: Identify winning patterns ──
    winning = [c for c in chains if c.get("won")]
    losing = [c for c in chains if c.get("verdict") and not c.get("won")]

    if winning:
        # Aggregate winning allocations
        agg_weights = {}
        total_sim = 0.0
        for w in winning:
            sim_weight = w["similarity"]
            total_sim += sim_weight
            for cid, wt in w["allocation"].items():
                agg_weights[cid] = agg_weights.get(cid, 0.0) + wt * sim_weight
        if total_sim > 0:
            agg_weights = {k: v / total_sim for k, v in agg_weights.items()}
        package["winning_patterns"] = [{
            "source": "similar_moment_winners",
            "n_winning": len(winning),
            "n_losing": len(losing),
            "suggested_weights": agg_weights,
        }]

    # ── Stage 4: Check active theories ──
    theories_applied = _check_theories(current_room, net_signals)
    package["theories_applied"] = theories_applied

    # ── Stage 5: Synthesize confidence ──
    n_similar = len(similar)
    n_winning = len(winning)
    n_chains = len(chains)
    n_theories = len([t for t in theories_applied if t.get("applies")])

    # Confidence grows with evidence depth
    base_conf = min(0.8, n_similar * 0.08 + n_winning * 0.12 + n_theories * 0.1)
    # Penalize if losing decisions dominate
    if chains and len(losing) > len(winning):
        base_conf *= 0.6
    package["confidence"] = round(base_conf, 4)
    package["query_depth"] = n_similar + n_chains + n_theories

    # Build allocation signal from winning patterns
    if package["winning_patterns"]:
        package["allocation_signal"] = package["winning_patterns"][0].get("suggested_weights", {})

    return package


def _check_theories(room: dict[str, Any],
                     net_signals: dict[str, Any] | None = None) -> list[dict]:
    """Check which active theories apply to current conditions."""
    results = []
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM theories WHERE is_active=1 ORDER BY confidence DESC LIMIT 20"
        ).fetchall()
    for r in rows:
        conditions = jload(r["conditions_json"], {})
        applies = _theory_matches(conditions, room, net_signals)
        results.append({
            "theory_id": r["id"],
            "description": r["description"],
            "prediction": r["prediction"],
            "confidence": float(r["confidence"]),
            "evidence": r["evidence_count"],
            "confirmed_ratio": (r["confirmed_count"] / max(1, r["evidence_count"])),
            "applies": applies,
        })
    return results


def _theory_matches(conditions: dict, room: dict[str, Any],
                     net_signals: dict | None = None) -> bool:
    """Check if theory conditions match current state.
    Supports room, pressure, visibility, net longevity, and concentration conditions."""
    for key, expected in conditions.items():
        if key == "room_tag" and room.get("room_tag") != expected:
            return False
        if key == "pressure_above" and room.get("pressure", 0) < expected:
            return False
        if key == "pressure_below" and room.get("pressure", 0) > expected:
            return False
        if key == "visibility_above" and room.get("visibility", 0) < expected:
            return False
        if key == "net_longevity_above" and net_signals:
            if net_signals.get("max_longevity", 0) < expected:
                return False
        # Concentration conditions (evaluated when decision context is available)
        # These match broadly — the theory applies to any state with the matching room
        if key == "concentration_regime":
            # "high", "medium", "low" — matches if room tag matches the paired room_tag
            pass  # concentration_regime is informational, room_tag does the filtering
    return True


# ══════════════════════════════════════════════════
# DECISION & MEMORY STORAGE
# ══════════════════════════════════════════════════

def store_decision(room: dict, allocation: dict[str, float],
                    coin_decisions: list[dict], warnings: list[dict],
                    notes: dict, source: str,
                    foveal_used: bool = False,
                    kg_confidence: float = 0.0) -> int:
    with tx() as conn:
        cur = conn.execute(
            """INSERT INTO decisions
               (ts, mode, room_json, allocation_json, coin_decisions_json,
                warnings_json, notes_json, source, foveal_used, kg_confidence,
                benchmark_snapshot_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (time.time(), notes.get("mode", "hold"), jdump(room),
             jdump(allocation), jdump(coin_decisions), jdump(warnings),
             jdump(notes), source, 1 if foveal_used else 0, kg_confidence,
             jdump(notes.get("benchmarks", {}))),
        )
        did = int(cur.lastrowid)
        # Link decision to portfolio self
        dnode = _get_node_id(conn, "decision", f"decision:{did}",
                              f"Decision {did}", {"decision_id": did})
        portfolio = _get_node_id(conn, "portfolio_self", "portfolio_self", "Portfolio Self")
        _upsert_edge(conn, portfolio, dnode, "policy", 1.0)
        for item in coin_decisions:
            if item.get("target_weight", 0) > 0.001:
                cnode = _get_node_id(conn, "coin", item["coin_id"], item["symbol"], item)
                _upsert_edge(conn, dnode, cnode, "policy",
                              float(item.get("target_weight", 0)),
                              meta={"action": item.get("action", "hold")})
    return did


def create_warning_nodes(warnings: list[dict], observation_id: int | None = None) -> list[int]:
    out = []
    with tx() as conn:
        critic = _get_node_id(conn, "critic", "critic", "Critic")
        for w in warnings:
            nid = _get_node_id(conn, "warning", w["code"],
                                w["code"].replace("_", " ").title(), w)
            conn.execute("UPDATE nodes SET ts=?, meta_json=? WHERE id=?",
                         (time.time(), jdump(w), nid))
            _upsert_edge(conn, critic, nid, "semantic",
                          float(w.get("severity", 0.5)))
            if observation_id:
                _upsert_edge(conn, observation_id, nid, "semantic",
                              float(w.get("severity", 0.5)))
            out.append(nid)
    return out


def update_coin_memory(room_tag: str, allocation: dict[str, float],
                        excess_vs_equal: float) -> None:
    sign = 1 if excess_vs_equal >= 0 else -1
    magnitude = abs(excess_vs_equal)
    with tx() as conn:
        for cid, w in allocation.items():
            if w <= 0:
                continue
            row = conn.execute(
                "SELECT * FROM coin_memory WHERE coin_id=? AND room_tag=?",
                (cid, room_tag),
            ).fetchone()
            support = (row["support"] if row else 0.0) + (magnitude * w if sign > 0 else 0.0)
            avoid = (row["avoid"] if row else 0.0) + (magnitude * w if sign < 0 else 0.0)
            obs = (row["observations"] if row else 0) + 1
            conn.execute(
                "INSERT OR REPLACE INTO coin_memory (coin_id, room_tag, support, avoid, observations, updated_ts) VALUES (?,?,?,?,?,?)",
                (cid, room_tag, support, avoid, obs, time.time()),
            )


def get_coin_memory(room_tag: str) -> dict[str, dict[str, float]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM coin_memory WHERE room_tag=?", (room_tag,)
        ).fetchall()
    return {
        r["coin_id"]: {"support": float(r["support"]), "avoid": float(r["avoid"]),
                        "observations": int(r["observations"])}
        for r in rows
    }


# ══════════════════════════════════════════════════
# THEORY OPERATIONS
# ══════════════════════════════════════════════════

def store_theory(description: str, conditions: dict, prediction: str,
                  confidence: float = 0.5, source: str = "dreamer") -> int:
    with tx() as conn:
        cur = conn.execute(
            """INSERT INTO theories
               (ts, description, conditions_json, prediction, confidence,
                evidence_count, confirmed_count, source, meta_json)
               VALUES (?,?,?,?,?,1,0,?,?)""",
            (time.time(), description, jdump(conditions), prediction,
             confidence, source, jdump({})),
        )
        return int(cur.lastrowid)


def update_theory(theory_id: int, confirmed: bool, bar_id: int = 0) -> None:
    with tx() as conn:
        if confirmed:
            conn.execute(
                "UPDATE theories SET evidence_count=evidence_count+1, confirmed_count=confirmed_count+1, last_tested_bar=? WHERE id=?",
                (bar_id, theory_id),
            )
        else:
            conn.execute(
                "UPDATE theories SET evidence_count=evidence_count+1, last_tested_bar=? WHERE id=?",
                (bar_id, theory_id),
            )
        # Update confidence based on confirmed ratio
        row = conn.execute("SELECT * FROM theories WHERE id=?", (theory_id,)).fetchone()
        if row and row["evidence_count"] > 0:
            ratio = row["confirmed_count"] / row["evidence_count"]
            new_conf = 0.3 * ratio + 0.7 * row["confidence"]  # smooth update
            conn.execute("UPDATE theories SET confidence=? WHERE id=?",
                         (new_conf, theory_id))


def get_active_theories(min_confidence: float = 0.0) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM theories WHERE is_active=1 AND confidence>=? ORDER BY confidence DESC LIMIT 30",
            (min_confidence,),
        ).fetchall()
    return [
        {"id": r["id"], "description": r["description"],
         "conditions": jload(r["conditions_json"], {}),
         "prediction": r["prediction"],
         "confidence": float(r["confidence"]),
         "evidence_count": r["evidence_count"],
         "confirmed_count": r["confirmed_count"],
         "confirmed_ratio": r["confirmed_count"] / max(1, r["evidence_count"]),
         "source": r["source"]}
        for r in rows
    ]


def prune_theories(min_evidence: int = 3, min_ratio: float = 0.25) -> int:
    """Deactivate theories that have been tested enough and failed."""
    pruned = 0
    with tx() as conn:
        rows = conn.execute(
            "SELECT * FROM theories WHERE is_active=1 AND evidence_count>=?",
            (min_evidence,),
        ).fetchall()
        for r in rows:
            ratio = r["confirmed_count"] / max(1, r["evidence_count"])
            if ratio < min_ratio:
                conn.execute("UPDATE theories SET is_active=0 WHERE id=?", (r["id"],))
                pruned += 1
    return pruned


# ══════════════════════════════════════════════════
# FOCUS GRAPH (for UI)
# ══════════════════════════════════════════════════

def focus_graph(limit: int = 40) -> dict[str, Any]:
    with connect() as conn:
        nrows = conn.execute(
            "SELECT * FROM nodes ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
        ids = [int(r["id"]) for r in nrows]
        erows = conn.execute(
            f"SELECT * FROM edges WHERE from_id IN ({','.join('?' * len(ids))}) "
            f"OR to_id IN ({','.join('?' * len(ids))}) ORDER BY ts DESC LIMIT ?",
            (*ids, *ids, limit * 3),
        ).fetchall() if ids else []
    nodes = [
        {"id": int(r["id"]), "kind": r["kind"], "label": r["label"],
         "usefulness": float(r["usefulness"]),
         "meta": jload(r["meta_json"], {})}
        for r in nrows
    ]
    edges = [
        {"from": int(r["from_id"]), "to": int(r["to_id"]),
         "channel": r["channel"], "weight": float(r["weight"]),
         "confidence": float(r["confidence"])}
        for r in erows
    ]
    return {"nodes": nodes, "edges": edges}


# ══════════════════════════════════════════════════
# KG STATISTICS
# ══════════════════════════════════════════════════

def get_stats() -> dict[str, Any]:
    with connect() as conn:
        n_nodes = conn.execute("SELECT COUNT(*) AS n FROM nodes").fetchone()["n"]
        n_edges = conn.execute("SELECT COUNT(*) AS n FROM edges").fetchone()["n"]
        n_theories = conn.execute("SELECT COUNT(*) AS n FROM theories WHERE is_active=1").fetchone()["n"]
        n_moments = conn.execute("SELECT COUNT(*) AS n FROM nodes WHERE kind='moment'").fetchone()["n"]
        n_decisions = conn.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()["n"]
        n_reviews = conn.execute("SELECT COUNT(*) AS n FROM reviews").fetchone()["n"]
        n_epochs = conn.execute("SELECT COUNT(*) AS n FROM epoch_summaries").fetchone()["n"]

        # Channel distribution
        channels = {}
        rows = conn.execute("SELECT channel, COUNT(*) AS cnt, AVG(weight) AS avg_w FROM edges GROUP BY channel").fetchall()
        for r in rows:
            channels[r["channel"]] = {"count": r["cnt"], "avg_weight": round(float(r["avg_w"]), 4)}

        # Router health
        active_routers = conn.execute(
            "SELECT COUNT(*) AS n FROM nodes WHERE router_json != '{}'"
        ).fetchone()["n"]

    return {
        "nodes": n_nodes, "edges": n_edges, "moments": n_moments,
        "decisions": n_decisions, "reviews": n_reviews,
        "active_theories": n_theories, "epoch_summaries": n_epochs,
        "active_routers": active_routers,
        "edge_channels": channels,
        "edge_density": round(n_edges / max(n_nodes, 1), 2),
    }
