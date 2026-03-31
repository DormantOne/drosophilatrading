"""
File: biopsy.py
Role: Build human-readable and full-JSON biopsy payloads including KG health,
      foveal trust, net longevity, theory status, and program recap.
Depends on: pathlib, config.py, db.py, kg.py, analytics.py, llm.py, dreamer.py
Used by: runtime.py, app.py
Writes persistent state: no
Calls LLM: no
Must preserve:
- biopsy tells the truth even when the organism is losing
- full JSON is copyable and schema-stable
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analytics import build_room_and_legends
from config import BASE_DIR, FILE_RECAP_MODULES
from db import connect, jload
import kg
import llm
import dreamer
import learned_params


def _program_recap() -> list[dict[str, Any]]:
    out = []
    for name in FILE_RECAP_MODULES:
        path = BASE_DIR / name
        try:
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            excerpt = "\n".join(lines[:28])
            out.append({"file": name, "excerpt": excerpt})
        except Exception as e:
            out.append({"file": name, "excerpt": f"<unreadable: {e}>"})
    return out


def build_biopsy(runtime, kind="system", node_id=None, include_files=True) -> dict[str, Any]:
    with connect() as conn:
        decisions = conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 1").fetchone()
        reviews = conn.execute("SELECT * FROM reviews ORDER BY id DESC LIMIT 10").fetchall()
        bars = runtime._latest_bars(conn, 64)
        snap = runtime._latest_snapshot(conn)
        room, legends = build_room_and_legends(bars, snap) if snap and bars else ({}, [])
        eq = runtime._get_benchmark(conn, "equal_hold") or {"nav": 1.0, "weights": {}}
        heur = runtime._get_benchmark(conn, "trajectory_heuristic") or {"nav": 1.0, "weights": {}}
        state = runtime._current_state(conn)
        graph = kg.focus_graph(40)
        warnings = state.get("meta", {}).get("warnings", [])

        summary = _human_summary(state, room, eq["nav"], heur["nav"], warnings)

        payload = {
            "kind": kind,
            "summary": summary,
            "state": state,
            "room": room,
            "navs": {"organism": state["nav"], "equal_hold": eq["nav"],
                     "trajectory_heuristic": heur["nav"]},
            "current_weights": state["weights"],
            "warnings": warnings,
            "last_decision": {
                "id": decisions["id"] if decisions else None,
                "mode": decisions["mode"] if decisions else None,
                "foveal_used": decisions["foveal_used"] if decisions else False,
                "kg_confidence": float(decisions["kg_confidence"]) if decisions else 0,
                "room": jload(decisions["room_json"], {}) if decisions else {},
                "allocation": jload(decisions["allocation_json"], {}) if decisions else {},
                "coin_decisions": jload(decisions["coin_decisions_json"], []) if decisions else [],
                "notes": jload(decisions["notes_json"], {}) if decisions else {},
            },
            "recent_reviews": [jload(r["verdict_json"], {}) for r in reviews],
            "graph": graph,
            "kg_stats": kg.get_stats(),
            "theories": kg.get_active_theories(),
            "foveal_stats": llm.get_foveal_stats(),
            "dream_stats": dreamer.get_dream_stats(),
            "net_signal": runtime.net_pool.get_longevity_signal(),
            "net_list": runtime.net_pool.get_net_list(),
            "coin_legends": legends,
            "learned_params": learned_params.get_summary(),
        }

        if kind == "node" and node_id is not None:
            row = conn.execute("SELECT * FROM nodes WHERE id=?", (node_id,)).fetchone()
            if row:
                payload["node"] = {"id": row["id"], "kind": row["kind"],
                                    "label": row["label"],
                                    "usefulness": float(row["usefulness"]),
                                    "router": jload(row["router_json"], {}),
                                    "meta": jload(row["meta_json"], {})}
                erows = conn.execute(
                    "SELECT * FROM edges WHERE from_id=? OR to_id=? ORDER BY id DESC LIMIT 40",
                    (node_id, node_id),
                ).fetchall()
                payload["node_edges"] = [
                    {"from": e["from_id"], "to": e["to_id"], "channel": e["channel"],
                     "weight": float(e["weight"]), "confidence": float(e["confidence"]),
                     "meta": jload(e["meta_json"], {})}
                    for e in erows
                ]

        if include_files:
            payload["program_recap"] = _program_recap()
        return payload


def _human_summary(state, room, eq_nav, heur_nav, warnings) -> str:
    gap_eq = (state["nav"] - eq_nav) * 10000
    gap_heur = (state["nav"] - heur_nav) * 10000
    top_warning = warnings[0]["code"] if warnings else "none"
    foveal = llm.get_foveal_stats()
    trust = foveal.get("trust_score", 0.5)
    return (
        f"Mode={state['mode']} source={state['source']}. "
        f"Room={room.get('room_tag','?')} vis={room.get('visibility',0):.2f}. "
        f"NAV {state['nav']:.4f}; vs equal {gap_eq:+.1f}bps; vs heuristic {gap_heur:+.1f}bps. "
        f"Foveal trust={trust:.2f}. Warning={top_warning}."
    )
