"""
File: runtime.py
Role: Living runtime: feed/sample/decision/dream clocks, benchmark accounting,
      KG updates, net training, foveal activation, lead-in phase, runner loop.
Depends on: time, json, threading, traceback, numpy,
            config, db, feed, analytics, executive, kg, vectors, nets, llm, dreamer, trajectory_engine, lenses
Used by: app.py, biopsy.py
Writes persistent state: yes
Calls LLM: indirectly via executive → llm
Must preserve:
- live-only operation
- separate feed/sample/decision/dream clocks
- true equal-hold accounting
- restart-safe state
- lead-in phase for new coins/cold start
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from typing import Any

import numpy as np

from analytics import build_room_and_legends, trajectory_heuristic_weights
from config import (
    DECISION_SECONDS, FEED_SECONDS, LEADIN_BARS, PROCESS_LOG_LIMIT,
    RUNNER_HEARTBEAT_SECONDS, SAMPLE_SECONDS, STATE_PATH, TOP_N,
)
from db import connect, fetch_events, init_db, jdump, jload, log_event, tx, save_persistent, load_persistent
from executive import build_allocation, choose_mode
from feed import LiveFeedError, bootstrap_from_sparkline, fetch_live_or_cache, universe_hash
from vectors import compute_market_fingerprint
from nets import NetPool
from lenses import LENS_NAMES, apply_lens
import trajectory_engine as TE
import kg
import llm
import dreamer


class Runtime:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.runner_thread: threading.Thread | None = None
        self.runner_stop = threading.Event()
        self.runner_live = False
        self.net_pool = NetPool()
        self._feed_clock = 0.0
        self._sample_clock = 0.0
        self._decision_clock = 0.0
        self._dream_clock = 0.0
        # NAV history for charting
        self._nav_history: list[dict] = []  # [{ts, organism, equal_hold, trajectory_heuristic, step}]
        self._max_nav_history = 2000
        # Cached TE result and net adjustments for threading through
        self._te_result: dict | None = None
        self._net_adjustments: np.ndarray | None = None
        init_db()
        kg.init_kg()
        self._load_or_bootstrap()

    def _load_or_bootstrap(self) -> None:
        with self.lock:
            with tx() as conn:
                bar_count = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]
                if bar_count == 0:
                    try:
                        boot = bootstrap_from_sparkline()
                        snap = boot["snapshot"]
                        self._store_raw_tick(conn, snap)
                        for b in boot["bars"]:
                            conn.execute(
                                "INSERT INTO bars (ts, source, quality, universe_json, prices_json, returns_json, features_json) VALUES (?,?,?,?,?,?,?)",
                                (b["ts"], b["source"], b["quality"], jdump(b["universe"]),
                                 jdump(b["prices"]), jdump(b["returns"]), jdump({})),
                            )
                            # Feed trajectory engine
                            rets_arr = [b["returns"].get(cid, 0.0) for cid in b["universe"][:TOP_N]]
                            TE.push_returns(rets_arr)
                        log_event("bootstrap", "Sparkline bootstrap complete", {"bars": len(boot["bars"])})
                    except Exception as e:
                        log_event("bootstrap_error", f"Bootstrap failed: {e}", {})
                self._ensure_state_rows(conn)
                # ── Replay recent bars into trajectory engine buffer ──
                self._replay_te_buffer(conn)
        # ── Restore persistent in-memory state ──
        self._restore_persistent_state()

    def _ensure_state_rows(self, conn) -> None:
        row = conn.execute("SELECT * FROM organism_state WHERE singleton=1").fetchone()
        if not row:
            conn.execute(
                "INSERT INTO organism_state (singleton, mode, source, current_weights_json, nav, meta_json) VALUES (1,'init','unavailable','{}',1.0,'{}')"
            )

    def _replay_te_buffer(self, conn) -> None:
        """Replay recent bars into the trajectory engine so it has structural
        data immediately after restart. Needs ~75 bars for full cross_agreement
        and regime_health; ~35 for basic stability."""
        # Clear any existing buffer (bootstrap may have partially filled it)
        TE.returns_buffer.clear()
        # TE's max buffer is 500, LONG_WINDOW + STABILITY_LAG = 75
        replay_limit = 100  # a bit more than needed for margin
        rows = conn.execute(
            "SELECT universe_json, returns_json FROM bars ORDER BY id DESC LIMIT ?",
            (replay_limit,)
        ).fetchall()
        if not rows:
            return
        # Rows come newest-first, we need chronological order
        for row in reversed(rows):
            universe = jload(row["universe_json"], [])
            rets = jload(row["returns_json"], {})
            if universe and rets:
                rets_arr = [rets.get(cid, 0.0) for cid in universe[:TOP_N]]
                TE.push_returns(rets_arr)
        n = len(rows)
        # Compute initial TE result so it's available before first sample
        self._te_result = TE.compute_all()
        has_te = self._te_result is not None
        print(f"[runtime] replayed {n} bars into trajectory engine buffer (TE active: {has_te})")
        log_event("restore", f"TE buffer replayed ({n} bars, active={has_te})", {})

    def _restore_persistent_state(self) -> None:
        """Restore cerebellum (nets) and NAV history from DB."""
        # Restore nets
        net_data = load_persistent("net_pool_state")
        if net_data:
            ok = self.net_pool.load_state(net_data)
            if ok:
                log_event("restore", "Cerebellum restored from DB",
                          {"step_count": net_data.get("step_count", 0),
                           "n_nets": len(net_data.get("nets", []))})
            else:
                log_event("restore", "Cerebellum restore failed — starting fresh", {})
        else:
            print("[runtime] no saved net state — starting fresh")

        # Restore NAV history
        nav_data = load_persistent("nav_history")
        if nav_data and isinstance(nav_data, list):
            self._nav_history = nav_data[-self._max_nav_history:]
            print(f"[runtime] restored {len(self._nav_history)} NAV history points")
            log_event("restore", f"NAV history restored ({len(self._nav_history)} points)", {})
        else:
            print("[runtime] no saved NAV history")

    def _save_persistent_state(self) -> None:
        """Save cerebellum and NAV history to DB. Called after decisions and samples."""
        try:
            save_persistent("net_pool_state", self.net_pool.save_state())
            save_persistent("nav_history", self._nav_history[-self._max_nav_history:])
        except Exception as e:
            print(f"[runtime] persistent save failed: {e}")

    def _store_raw_tick(self, conn, snap: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO raw_ticks (ts, source, universe_json, prices_json, snapshot_json) VALUES (?,?,?,?,?)",
            (snap["ts"], snap["source"], jdump(snap["universe"]), jdump(snap["prices"]), jdump(snap)),
        )

    def _latest_snapshot(self, conn) -> dict[str, Any] | None:
        row = conn.execute("SELECT snapshot_json FROM raw_ticks ORDER BY id DESC LIMIT 1").fetchone()
        return jload(row["snapshot_json"], None) if row else None

    def _latest_bars(self, conn, limit: int = 64) -> list[dict[str, Any]]:
        rows = conn.execute("SELECT * FROM bars ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in reversed(rows):
            out.append({
                "id": r["id"], "ts": r["ts"], "source": r["source"],
                "quality": r["quality"],
                "universe": jload(r["universe_json"], []),
                "prices": jload(r["prices_json"], {}),
                "returns": jload(r["returns_json"], {}),
                "features": jload(r["features_json"], {}),
            })
        return out

    def _current_state(self, conn) -> dict[str, Any]:
        row = conn.execute("SELECT * FROM organism_state WHERE singleton=1").fetchone()
        return {
            "mode": row["mode"], "source": row["source"],
            "weights": jload(row["current_weights_json"], {}),
            "nav": float(row["nav"]),
            "last_bar_id": row["last_bar_id"],
            "last_decision_id": row["last_decision_id"],
            "meta": jload(row["meta_json"], {}),
        }

    def _set_current_state(self, conn, **kw) -> None:
        conn.execute(
            "UPDATE organism_state SET mode=?, source=?, current_weights_json=?, nav=?, last_bar_id=?, last_decision_id=?, meta_json=? WHERE singleton=1",
            (kw["mode"], kw["source"], jdump(kw["weights"]), kw["nav"],
             kw.get("last_bar_id"), kw.get("last_decision_id"), jdump(kw.get("meta", {}))),
        )

    def _get_benchmark(self, conn, kind: str) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM benchmark_state WHERE kind=?", (kind,)).fetchone()
        if not row:
            return None
        return {"kind": row["kind"], "universe_hash": row["universe_hash"],
                "weights": jload(row["weights_json"], {}),
                "nav": float(row["nav"]), "meta": jload(row["meta_json"], {})}

    def _set_benchmark(self, conn, kind, weights, nav, uhash, meta) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO benchmark_state (kind, initialized_ts, universe_hash, weights_json, nav, meta_json) VALUES (?, COALESCE((SELECT initialized_ts FROM benchmark_state WHERE kind=?), ?), ?, ?, ?, ?)",
            (kind, kind, time.time(), uhash, jdump(weights), nav, jdump(meta)),
        )

    def pulse(self, feed=True, sample=True, decide=True) -> dict[str, Any]:
        with self.lock:
            with tx() as conn:
                try:
                    now = time.time()
                    if feed and (now - self._feed_clock >= FEED_SECONDS):
                        self._pulse_feed(conn)
                        self._feed_clock = now
                    if sample and (now - self._sample_clock >= SAMPLE_SECONDS):
                        self._pulse_sample(conn)
                        self._sample_clock = now
                    if decide and (now - self._decision_clock >= DECISION_SECONDS):
                        self._pulse_decide(conn)
                        self._decision_clock = now
                    # Dream during decide cycles
                    bar_count = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]
                    dreamer.maybe_dream(bar_count)
                    return {"ok": True, "overview": self.get_overview()}
                except Exception as e:
                    log_event("error", f"Pulse failed: {e}", {"trace": traceback.format_exc()[-2000:]})
                    raise

    def _pulse_feed(self, conn) -> None:
        snap = fetch_live_or_cache()
        self._store_raw_tick(conn, snap)
        log_event("feed", "Fetched live market snapshot",
                  {"source": snap.get("source"), "universe_hash": snap.get("universe_hash")})

    def _pulse_sample(self, conn) -> None:
        snap = self._latest_snapshot(conn)
        if not snap:
            raise LiveFeedError("No live snapshot for sampling")
        bars = self._latest_bars(conn, 2)
        prev_prices = bars[-1]["prices"] if bars else {}
        rets = {}
        for cid, p in snap["prices"].items():
            pp = prev_prices.get(cid)
            rets[cid] = ((p / pp) - 1.0) if pp and pp > 0 else 0.0

        conn.execute(
            "INSERT INTO bars (ts, source, quality, universe_json, prices_json, returns_json, features_json) VALUES (?,?,?,?,?,?,?)",
            (time.time(), snap.get("source", "live"),
             "complete" if snap.get("source") == "live" else "stale",
             jdump(snap["universe"]), jdump(snap["prices"]), jdump(rets), jdump({})),
        )
        new_bar = conn.execute("SELECT * FROM bars ORDER BY id DESC LIMIT 1").fetchone()
        bar_id = int(new_bar["id"])

        # Feed trajectory engine
        rets_arr = [rets.get(cid, 0.0) for cid in snap["universe"][:TOP_N]]
        TE.push_returns(rets_arr)

        # Train nets and cache TE result + net adjustments for _pulse_decide
        fp = TE.compute_all()
        self._te_result = fp  # cache for analytics in _pulse_decide
        self._net_adjustments = None
        if fp is not None:
            self.net_pool.update_cluster_info(fp["labels"], fp["membership"])
            lens_features = {name: apply_lens(name, fp, fp["global"]) for name in LENS_NAMES}
            adj, _ = self.net_pool.compute_adjustments(lens_features, fp["labels"], fp["membership"])
            self._net_adjustments = adj  # cache cerebellum output for executive

            heur_port = np.ones(TOP_N) / TOP_N
            self.net_pool.store_current_portfolios(heur_port)
            step_rets = np.array(rets_arr, dtype=np.float64)
            bench_ret = float(np.mean(step_rets)) if step_rets.size else 0.0
            self.net_pool.realize_and_record(step_rets, bench_ret, features_active=True)
            self.net_pool.train_all()
            self.net_pool.update_modes()
            self.net_pool.maybe_cull(self.net_pool.step_count)

        self._update_navs_for_bar(conn, bar_id)
        log_event("sample", f"Bar {bar_id}", {"source": snap.get("source")})
        # Persist cerebellum + NAV history after net training
        self._save_persistent_state()

    def _update_navs_for_bar(self, conn, bar_id: int) -> None:
        bar = conn.execute("SELECT * FROM bars WHERE id=?", (bar_id,)).fetchone()
        rets = jload(bar["returns_json"], {})
        state = self._current_state(conn)
        org_ret = sum(float(state["weights"].get(cid, 0.0)) * float(rets.get(cid, 0.0)) for cid in rets)
        self._set_current_state(conn, mode=state["mode"], source=bar["source"],
                                 weights=state["weights"],
                                 nav=max(0.01, state["nav"] * (1 + org_ret)),
                                 last_bar_id=bar_id,
                                 last_decision_id=state["last_decision_id"],
                                 meta=state["meta"])
        universe = jload(bar["universe_json"], [])
        uhash = universe_hash(universe)

        for kind in ("equal_hold", "trajectory_heuristic"):
            bm = self._get_benchmark(conn, kind)
            if not bm or bm["universe_hash"] != uhash:
                w = {cid: 1.0 / len(universe) for cid in universe} if universe else {}
                self._set_benchmark(conn, kind, w, 1.0, uhash, {"kind": kind})
                bm = self._get_benchmark(conn, kind)
            bm_ret = sum(float(bm["weights"].get(cid, 0.0)) * float(rets.get(cid, 0.0)) for cid in rets)
            self._set_benchmark(conn, kind, bm["weights"], max(0.01, bm["nav"] * (1 + bm_ret)), uhash, bm["meta"])

        # ── Accumulate NAV history for charting ──
        updated_state = self._current_state(conn)
        eq_bm = self._get_benchmark(conn, "equal_hold") or {"nav": 1.0}
        heur_bm = self._get_benchmark(conn, "trajectory_heuristic") or {"nav": 1.0}
        self._nav_history.append({
            "ts": time.time(),
            "step": bar_id,
            "organism": round(updated_state["nav"], 6),
            "equal_hold": round(eq_bm["nav"], 6),
            "trajectory_heuristic": round(heur_bm["nav"], 6),
        })
        if len(self._nav_history) > self._max_nav_history:
            self._nav_history = self._nav_history[-self._max_nav_history:]

    def _pulse_decide(self, conn) -> None:
        snap = self._latest_snapshot(conn)
        bars = self._latest_bars(conn, 64)
        bar_count = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]

        if not snap or len(bars) < 8:
            log_event("decide_skip", "Not enough structure", {"bars": len(bars)})
            return

        # ── Lead-in check ──
        if bar_count < LEADIN_BARS:
            log_event("leadin", f"Lead-in phase: {bar_count}/{LEADIN_BARS} bars", {})
            return

        room, legends = build_room_and_legends(bars, snap, te_result=self._te_result)
        obs_id = kg.create_moment(room, legends, snap.get("source", "unavailable"),
                                   embedding=compute_market_fingerprint(
                                       {lg["coin_id"]: lg["latest_return"] for lg in legends},
                                       snap["universe"], snap["prices"], room, bars),
                                   bar_id=bar_count)
        kg.upsert_coin_nodes(legends)

        warnings = self._build_warnings(room, snap.get("source", "unavailable"), conn)
        kg.create_warning_nodes(warnings, obs_id)

        state = self._current_state(conn)
        equal_nav = (self._get_benchmark(conn, "equal_hold") or {"nav": 1.0})["nav"]

        # ── KG multi-step query ──
        embedding = compute_market_fingerprint(
            {lg["coin_id"]: lg["latest_return"] for lg in legends},
            snap["universe"], snap["prices"], room, bars)
        net_signal = self.net_pool.get_longevity_signal()
        kg_package = kg.multi_step_query(embedding, room, net_signal)

        # ── Mode selection (informed by KG and nets) ──
        mode, mode_meta = choose_mode(room, warnings, state["nav"], equal_nav,
                                       kg_confidence=kg_package.get("confidence", 0),
                                       net_signal=net_signal)

        # ── Foveal activation (conditional) ──
        foveal_result = None
        if llm.should_activate(kg_package.get("confidence", 0), warnings, net_signal):
            benchmarks = {
                "organism": state["nav"],
                "equal_hold": equal_nav,
                "trajectory_heuristic": (self._get_benchmark(conn, "trajectory_heuristic") or {"nav": 1.0})["nav"],
            }
            foveal_result = llm.foveal_review(
                room, legends, kg_package, net_signal,
                warnings, state["weights"], benchmarks)
            if foveal_result.get("error"):
                log_event("foveal_error", foveal_result["error"], {})
                llm.foveal_stats["autonomic_decisions"] += 1
            else:
                log_event("foveal", f"Fovea activated: {foveal_result.get('stages_completed',0)} stages",
                          {"confidence": foveal_result.get("confidence", 0)})
        else:
            llm.foveal_stats["autonomic_decisions"] += 1

        # ── Build allocation (with cerebellum wired in) ──
        memory = kg.get_coin_memory(room["room_tag"])
        weights, coin_decisions, decision_meta = build_allocation(
            room, legends, memory, state["weights"], warnings, mode_meta,
            kg_package=kg_package, foveal_result=foveal_result,
            net_signal=net_signal, net_adjustments=self._net_adjustments,
            universe=snap["universe"])

        if mode in ("hold", "watch"):
            weights = state["weights"] or weights

        # Update trajectory heuristic benchmark
        heur_w = trajectory_heuristic_weights(legends)
        heur_bm = self._get_benchmark(conn, "trajectory_heuristic") or {"nav": 1.0}
        self._set_benchmark(conn, "trajectory_heuristic", heur_w, heur_bm["nav"],
                             snap["universe_hash"], {"kind": "trajectory_rebalanced"})

        foveal_had_adj = bool(foveal_result and foveal_result.get("allocation_adjustments"))
        notes = {
            "mode": mode, "mode_meta": mode_meta, "decision_meta": decision_meta,
            "foveal_had_adjustments": foveal_had_adj,
            "benchmarks": {
                "equal_hold": round(equal_nav, 6),
                "trajectory_heuristic": round(heur_bm["nav"], 6),
            },
        }
        did = kg.store_decision(room, weights, coin_decisions, warnings, notes,
                                 snap.get("source", "unavailable"),
                                 foveal_used=bool(foveal_result and foveal_result.get("activated")),
                                 kg_confidence=kg_package.get("confidence", 0))

        self._set_current_state(conn, mode=mode, source=snap.get("source", "unavailable"),
                                 weights=weights, nav=state["nav"],
                                 last_bar_id=state["last_bar_id"],
                                 last_decision_id=did,
                                 meta={"room": room, "warnings": warnings})

        log_event("decision", f"Decision {did} mode={mode}",
                  {"room": room["room_tag"], "kg_conf": kg_package.get("confidence", 0),
                   "foveal": bool(foveal_result and foveal_result.get("activated"))})

        self._review_recent_decisions(conn)
        # Persist state after decision
        self._save_persistent_state()

    def _build_warnings(self, room, source, conn) -> list[dict]:
        state = self._current_state(conn)
        eq = self._get_benchmark(conn, "equal_hold") or {"nav": 1.0}
        warnings = []
        if source != "live":
            warnings.append({"code": "stale_feed", "severity": 0.9, "detail": source})
        if room["visibility"] < 0.5 or room["temperature"] == 0:
            warnings.append({"code": "low_visibility", "severity": 0.7})
        if state["nav"] < eq["nav"] - 0.01:
            warnings.append({"code": "benchmark_underperforming", "severity": 0.72,
                              "detail": {"organism": state["nav"], "equal": eq["nav"]}})
        if room["quietness"] > 0.9 and room["visibility"] < 0.65:
            warnings.append({"code": "theater_risk", "severity": 0.8})
        if room["pressure"] > 0.78:
            warnings.append({"code": "drawdown_heat", "severity": min(0.95, room["pressure"])})
        # Net longevity collapse warning
        sig = self.net_pool.get_longevity_signal()
        if sig.get("any_collapsed"):
            warnings.append({"code": "longevity_collapse", "severity": 0.85,
                              "detail": sig.get("collapsed_names", [])})
        return warnings

    def _review_recent_decisions(self, conn) -> None:
        state = self._current_state(conn)
        if not state["last_decision_id"] or not state["last_bar_id"]:
            return
        dec = conn.execute("SELECT * FROM decisions WHERE id=?", (state["last_decision_id"],)).fetchone()
        if not dec:
            return
        existing = conn.execute("SELECT COUNT(*) AS n FROM reviews WHERE decision_id=? AND horizon_bars=3", (dec["id"],)).fetchone()["n"]
        if existing:
            return
        bars = self._latest_bars(conn, 6)
        if len(bars) < 4:
            return
        allocation = jload(dec["allocation_json"], {})
        org = eq = heur = 1.0
        eqb = self._get_benchmark(conn, "equal_hold") or {"weights": {}}
        hb = self._get_benchmark(conn, "trajectory_heuristic") or {"weights": {}}
        for b in bars[-3:]:
            rets = b["returns"]
            org *= 1 + sum(float(allocation.get(cid, 0.0)) * float(rets.get(cid, 0.0)) for cid in rets)
            eq *= 1 + sum(float(eqb["weights"].get(cid, 0.0)) * float(rets.get(cid, 0.0)) for cid in rets)
            heur *= 1 + sum(float(hb["weights"].get(cid, 0.0)) * float(rets.get(cid, 0.0)) for cid in rets)
        verdict = {
            "organism_bps": round((org - 1) * 10000, 1),
            "equal_bps": round((eq - 1) * 10000, 1),
            "heuristic_bps": round((heur - 1) * 10000, 1),
            "won_vs_equal": org >= eq,
            "won_vs_heuristic": org >= heur,
        }
        conn.execute(
            "INSERT INTO reviews (decision_id, ts, horizon_bars, organism_return, equal_return, heuristic_return, verdict_json) VALUES (?,?,?,?,?,?,?)",
            (dec["id"], time.time(), 3, org - 1, eq - 1, heur - 1, jdump(verdict)),
        )
        room = jload(dec["room_json"], {})
        kg.update_coin_memory(room.get("room_tag", "mixed_room"), allocation, (org - eq))

        # Update foveal trust if LLM was used
        if dec["foveal_used"]:
            dec_notes = jload(dec["notes_json"], {})
            had_adj = dec_notes.get("foveal_had_adjustments", False)
            llm.update_foveal_trust(org - 1, eq - 1, had_adjustments=had_adj)

    def get_overview(self) -> dict[str, Any]:
        with self.lock:
            with connect() as conn:
                state = self._current_state(conn)
                snap = self._latest_snapshot(conn)
                bars = self._latest_bars(conn, 64)
                bar_count = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]
                if snap and bars:
                    room, legends = build_room_and_legends(bars, snap, te_result=self._te_result)
                else:
                    room = {"room_tag": "unavailable", "visibility": 0, "temperature": 0,
                            "humidity": 0, "pressure": 0, "thunder": 0, "wind": 0,
                            "breadth": 0, "dispersion": 0, "market_return": 0, "quietness": 1,
                            "regime_health": 0, "cross_agreement": 0, "stab_accel": 0}
                    legends = []
                eq = self._get_benchmark(conn, "equal_hold") or {"nav": 1.0}
                heur = self._get_benchmark(conn, "trajectory_heuristic") or {"nav": 1.0}
                decisions = conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 1").fetchone()
                last_decision = jload(decisions["coin_decisions_json"], []) if decisions else []
                last_notes = jload(decisions["notes_json"], {}) if decisions else {}
                last_conc = last_notes.get("decision_meta", {}).get("concentration", {})
                last_reflex = last_notes.get("decision_meta", {}).get("reflex_strength", 0.6)
                return {
                    "source": state["source"],
                    "runner_live": self.runner_live,
                    "intervals": {"feed": FEED_SECONDS, "sample": SAMPLE_SECONDS, "decision": DECISION_SECONDS},
                    "step": bar_count,
                    "leadin": bar_count < LEADIN_BARS,
                    "leadin_progress": f"{bar_count}/{LEADIN_BARS}",
                    "navs": {
                        "organism": round(state["nav"], 6),
                        "equal_hold": round(eq["nav"], 6),
                        "trajectory_heuristic": round(heur["nav"], 6),
                    },
                    "nav_history": self._nav_history[-500:],  # last 500 points for chart
                    "room": room,
                    "current_mode": state["mode"],
                    "current_weights": state["weights"],
                    "top_coin_decisions": last_decision,
                    "concentration": last_conc,
                    "reflex_strength": round(last_reflex, 4),
                    "legends": legends,
                    "events": fetch_events(PROCESS_LOG_LIMIT),
                    "graph": kg.focus_graph(36),
                    "kg_stats": kg.get_stats(),
                    "net_signal": self.net_pool.get_longevity_signal(),
                    "net_summary": self.net_pool.get_lens_summary(),
                    "foveal_stats": llm.get_foveal_stats(),
                    "foveal_history": llm.get_foveal_history(),
                    "dream_stats": dreamer.get_dream_stats(),
                    "theories": kg.get_active_theories(min_confidence=0.3),
                }

    def biopsy(self, kind="system", node_id=None, include_files=True):
        from biopsy import build_biopsy
        return build_biopsy(self, kind=kind, node_id=node_id, include_files=include_files)

    def runner_start(self, interval=None):
        if self.runner_live:
            return {"ok": True, "runner_live": True}
        self.runner_stop.clear()
        self.runner_live = True
        def _loop():
            while not self.runner_stop.is_set():
                try:
                    self.pulse(feed=True, sample=True, decide=True)
                except Exception as e:
                    log_event("runner_error", f"Runner pulse failed: {e}", {})
                self.runner_stop.wait(interval or RUNNER_HEARTBEAT_SECONDS)
            self.runner_live = False
        self.runner_thread = threading.Thread(target=_loop, daemon=True)
        self.runner_thread.start()
        return {"ok": True, "runner_live": True}

    def runner_stop_now(self):
        self.runner_stop.set()
        self.runner_live = False
        return {"ok": True, "runner_live": False}
