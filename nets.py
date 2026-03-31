"""
File: nets.py
Role: Tiny cluster-level neural nets with evolutionary learning and LONGEVITY tracking.
      Longevity = how many consecutive ticks a net has been predictive.
      This is a first-class KG input: sudden longevity collapse is a regime change signal.
Depends on: numpy, lenses.py, config.py
Used by: runtime.py, executive.py, kg.py
Writes persistent state: no (in-memory, rebuilt from replay on restart)
Calls LLM: no
Must preserve:
- 12 nets (3 per lens), ~1500 params each
- promote/demote lifecycle based on cumulative alpha
- longevity tracking as continuous signal, not just binary
"""

from __future__ import annotations

import numpy as np
from collections import deque

from lenses import LENS_DIM, LENS_NAMES
from config import TOP_N, N_CLUSTERS, N_NETS_PER_LENS, NET_PROMOTE_WINDOW, NET_LONGEVITY_THRESHOLD

HIDDEN = [32, 16, 8]
OUTPUT_DIM = N_CLUSTERS + 1  # 5 cluster nudges + 1 confidence

REPLAY_SIZE = 400
BATCH_SIZE = 24
MIN_REPLAY = 20
N_CANDIDATES = 6
MUTATE_SIGMA = 0.015
TRAIN_EVERY = 3
CULL_EVERY = 200
GRACE_TICKS = 80
MAX_CLUSTER_NUDGE = 0.08

PROMOTE_ALPHA = 0.0
DEMOTE_ALPHA = -0.0002
LEARNING_CONF_SCALE = 0.1


def _relu(x): return np.maximum(0, x)
def _sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
def _tanh(x): return np.tanh(x)


class TinyNet:
    def __init__(self, in_dim, out_dim, hidden=HIDDEN, seed=0):
        rng = np.random.RandomState(seed)
        self.layers = []
        dims = [in_dim] + list(hidden) + [out_dim]
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            W = rng.randn(dims[i], dims[i + 1]).astype(np.float64) * scale
            b = np.zeros(dims[i + 1], dtype=np.float64)
            self.layers.append((W, b))

    def forward(self, x):
        h = np.asarray(x, dtype=np.float64)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = _relu(h)
        nudges = _tanh(h[:N_CLUSTERS]) * MAX_CLUSTER_NUDGE
        conf = float(_sigmoid(h[N_CLUSTERS]))
        return nudges, conf

    def get_flat(self):
        return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in self.layers])

    def set_flat(self, flat):
        idx = 0
        new_layers = []
        for W, b in self.layers:
            nw, nb = W.size, b.size
            new_layers.append((flat[idx:idx + nw].reshape(W.shape).copy(),
                               flat[idx + nw:idx + nw + nb].copy()))
            idx += nw + nb
        self.layers = new_layers

    def n_params(self):
        return sum(W.size + b.size for W, b in self.layers)

    def mutate(self, sigma=MUTATE_SIGMA, seed=None):
        rng = np.random.RandomState(seed)
        new_flat = self.get_flat() + rng.randn(self.n_params()) * sigma
        clone = TinyNet.__new__(TinyNet)
        clone.layers = [(W.copy(), b.copy()) for W, b in self.layers]
        clone.set_flat(new_flat)
        return clone


def cluster_nudges_to_coin_weights(cluster_nudges, labels, membership):
    coin_adj = np.zeros(TOP_N)
    for i in range(TOP_N):
        c = int(labels[i])
        if 0 <= c < N_CLUSTERS:
            coin_adj[i] = cluster_nudges[c] * membership[i]
    return coin_adj


def make_net(name, lens_name, slot, seed=0):
    model = TinyNet(LENS_DIM, OUTPUT_DIM, seed=seed)
    return {
        "name": name, "lens": lens_name, "slot": slot,
        "model": model,
        "mode": "learning",
        "nav": 1.0, "birth_nav": 1.0, "birth_step": 0,
        "generation": 1,
        "nav_hist": deque([1.0], maxlen=3000),
        "replay": deque(maxlen=REPLAY_SIZE),
        "train_steps": 0,
        "last_cluster_nudges": np.zeros(N_CLUSTERS),
        "last_coin_adj": np.zeros(TOP_N),
        "last_confidence": 0.0,
        "last_loss": None,
        "rationale": f"gen1 {lens_name} slot {slot}",
        "n_params": model.n_params(),
        "total_return": 0.0, "tick_count": 0,
        "prev_port": None,
        "alpha_history": deque(maxlen=NET_PROMOTE_WINDOW + 10),
        "active_since": None, "times_promoted": 0, "times_demoted": 0,
        # ── LONGEVITY TRACKING ──
        "longevity": 0,           # consecutive ticks of positive alpha
        "max_longevity": 0,       # peak longevity ever achieved
        "longevity_history": deque(maxlen=200),  # recent longevity values
        "longevity_collapsed": False,  # flag: did longevity just collapse?
    }


def _evaluate_model(model, batch, labels, membership):
    if not batch:
        return 0.0
    total = 0.0
    for entry in batch:
        nudges, conf = model.forward(entry["features"])
        coin_adj = cluster_nudges_to_coin_weights(nudges, labels, membership)
        port = entry["heur_port"].copy() + coin_adj * conf
        port = np.maximum(port, 0)
        s = port.sum()
        if s > 0:
            port /= s
        total += float(np.dot(port[:TOP_N], entry["returns"][:TOP_N]))
    return total / len(batch)


class NetPool:
    def __init__(self):
        self.nets = []
        seed_idx = 0
        for lens in LENS_NAMES:
            for slot in range(N_NETS_PER_LENS):
                name = f"{lens[0].upper()}{slot + 1}"
                self.nets.append(make_net(name, lens, slot, seed=seed_idx * 13 + 7))
                seed_idx += 1
        self.step_count = 0
        self.cull_log = deque(maxlen=50)
        self._labels = np.zeros(TOP_N, dtype=int)
        self._membership = np.ones(TOP_N) * 0.5

    def update_cluster_info(self, labels, membership):
        self._labels = labels.copy()
        self._membership = membership.copy()

    def compute_adjustments(self, lens_features, labels, membership):
        total_adj = np.zeros(TOP_N)
        total_conf = 0.0
        details = []
        for net in self.nets:
            feat = lens_features.get(net["lens"])
            if feat is None:
                continue
            nudges, raw_conf = net["model"].forward(feat)
            conf = raw_conf if net["mode"] == "active" else raw_conf * LEARNING_CONF_SCALE
            coin_adj = cluster_nudges_to_coin_weights(nudges, labels, membership)
            net["last_cluster_nudges"] = nudges.copy()
            net["last_coin_adj"] = coin_adj.copy()
            net["last_confidence"] = conf
            net["_raw_confidence"] = raw_conf
            net["_last_features"] = feat.copy()
            total_adj += coin_adj * conf
            total_conf += conf
            details.append({
                "name": net["name"], "lens": net["lens"],
                "confidence": round(conf, 4), "mode": net["mode"],
                "longevity": net["longevity"],
                "max_longevity": net["max_longevity"],
            })
        blended = total_adj / total_conf if total_conf > 1e-8 else np.zeros(TOP_N)
        return np.clip(blended, -0.05, 0.05), details

    def realize_and_record(self, step_returns, bench_return, features_active=False):
        for net in self.nets:
            prev_port = net.get("prev_port")
            ret = float(np.dot(prev_port[:TOP_N], step_returns[:TOP_N])) if prev_port is not None else bench_return
            net["nav"] = max(0.01, net["nav"] * (1.0 + ret))
            net["nav_hist"].append(float(net["nav"]))
            net["total_return"] += ret
            net["tick_count"] += 1

            # ── Longevity tracking ──
            tick_alpha = 0.0
            if features_active:
                full_port = net.get("_full_conf_port")
                heur_port = net.get("_last_heur_port")
                if full_port is not None and heur_port is not None:
                    full_ret = float(np.dot(full_port[:TOP_N], step_returns[:TOP_N]))
                    heur_ret = float(np.dot(heur_port[:TOP_N], step_returns[:TOP_N]))
                    tick_alpha = full_ret - heur_ret
                    net["alpha_history"].append(tick_alpha)

            # Update longevity: consecutive ticks of positive (or zero) alpha
            prev_longevity = net["longevity"]
            if tick_alpha >= -0.00005:  # small tolerance for noise
                net["longevity"] += 1
                net["max_longevity"] = max(net["max_longevity"], net["longevity"])
            else:
                net["longevity"] = 0

            # Detect longevity collapse
            net["longevity_collapsed"] = (
                prev_longevity >= NET_LONGEVITY_THRESHOLD
                and net["longevity"] == 0
            )
            net["longevity_history"].append(net["longevity"])

            features = net.get("_last_features")
            heur_port = net.get("_last_heur_port")
            if prev_port is not None and features is not None and heur_port is not None:
                net["replay"].append({
                    "features": features.copy(),
                    "heur_port": heur_port.copy(),
                    "returns": step_returns[:TOP_N].copy(),
                })
        self.step_count += 1

    def store_current_portfolios(self, heuristic_port):
        for net in self.nets:
            coin_adj = net["last_coin_adj"]
            conf = net["last_confidence"]
            port = heuristic_port.copy() + coin_adj * conf
            port = np.maximum(port, 0)
            s = port.sum()
            if s > 0:
                port /= s
            net["prev_port"] = port.copy()
            raw_conf = net.get("_raw_confidence", conf)
            full_port = heuristic_port.copy() + coin_adj * raw_conf
            full_port = np.maximum(full_port, 0)
            s = full_port.sum()
            if s > 0:
                full_port /= s
            net["_full_conf_port"] = full_port.copy()
            net["_last_heur_port"] = heuristic_port.copy()

    def train_all(self):
        if self.step_count % TRAIN_EVERY != 0:
            return
        for net in self.nets:
            if len(net["replay"]) < MIN_REPLAY:
                continue
            _train_net(net, self._labels, self._membership)

    def update_modes(self):
        for net in self.nets:
            alpha_hist = list(net["alpha_history"])
            if len(alpha_hist) < NET_PROMOTE_WINDOW:
                continue
            cum_alpha = sum(alpha_hist[-NET_PROMOTE_WINDOW:])
            if net["mode"] == "learning" and cum_alpha > PROMOTE_ALPHA:
                net["mode"] = "active"
                net["active_since"] = self.step_count
                net["times_promoted"] += 1
            elif net["mode"] == "active" and cum_alpha < DEMOTE_ALPHA:
                net["mode"] = "learning"
                net["times_demoted"] += 1

    def maybe_cull(self, step):
        if step < CULL_EVERY or step % CULL_EVERY != 0:
            return
        for lens in LENS_NAMES:
            lens_nets = [n for n in self.nets if n["lens"] == lens]
            eligible = [n for n in lens_nets if (step - n["birth_step"]) >= GRACE_TICKS]
            if len(eligible) < 2:
                continue
            for n in eligible:
                n["_rate"] = n["total_return"] / max(1, n["tick_count"])
            eligible.sort(key=lambda n: n["_rate"])
            worst, best = eligible[0], eligible[-1]
            idx = self.nets.index(worst)
            sigma = MUTATE_SIGMA * (80 / max(step - best["birth_step"], 40))
            new_model = best["model"].mutate(sigma=sigma, seed=step * 7 + worst["slot"])
            old_nav = worst["nav"]
            old_gen = worst["generation"]
            new_net = make_net(worst["name"], worst["lens"], worst["slot"], seed=step)
            new_net["model"] = new_model
            new_net["generation"] = old_gen + 1
            new_net["birth_step"] = step
            new_net["nav"] = old_nav
            new_net["birth_nav"] = old_nav
            new_net["nav_hist"] = worst["nav_hist"]
            new_net["rationale"] = f"gen{old_gen + 1} from {best['name']}"
            self.nets[idx] = new_net
            self.cull_log.append({"step": step, "lens": lens,
                                  "culled": worst["name"], "from": best["name"],
                                  "gen": old_gen + 1})

    def get_longevity_signal(self) -> dict:
        """Aggregate longevity signal for the KG and executive."""
        active_nets = [n for n in self.nets if n["mode"] == "active"]
        all_longevities = [n["longevity"] for n in self.nets]
        active_longevities = [n["longevity"] for n in active_nets]
        any_collapsed = any(n["longevity_collapsed"] for n in self.nets)
        collapsed_names = [n["name"] for n in self.nets if n["longevity_collapsed"]]

        return {
            "max_longevity": max(all_longevities) if all_longevities else 0,
            "mean_longevity": float(np.mean(all_longevities)) if all_longevities else 0,
            "active_max_longevity": max(active_longevities) if active_longevities else 0,
            "active_mean_longevity": float(np.mean(active_longevities)) if active_longevities else 0,
            "n_above_threshold": sum(1 for l in all_longevities if l >= NET_LONGEVITY_THRESHOLD),
            "any_collapsed": any_collapsed,
            "collapsed_names": collapsed_names,
            "n_active": len(active_nets),
        }

    def get_net_list(self) -> list[dict]:
        out = []
        for n in sorted(self.nets, key=lambda x: x["nav"], reverse=True):
            rate = n["total_return"] / max(1, n["tick_count"])
            alpha_hist = list(n["alpha_history"])
            cum_alpha = sum(alpha_hist[-NET_PROMOTE_WINDOW:]) if len(alpha_hist) >= NET_PROMOTE_WINDOW else None
            out.append({
                "name": n["name"], "lens": n["lens"], "mode": n["mode"],
                "nav": round(n["nav"], 6), "rate": round(rate, 8),
                "confidence": round(n["last_confidence"], 4),
                "generation": n["generation"], "train_steps": n["train_steps"],
                "n_params": n["n_params"], "rationale": n["rationale"],
                "age": self.step_count - n["birth_step"],
                "cum_alpha_bps": round(cum_alpha * 10000, 2) if cum_alpha is not None else None,
                "longevity": n["longevity"],
                "max_longevity": n["max_longevity"],
                "longevity_collapsed": n["longevity_collapsed"],
                "promoted": n["times_promoted"], "demoted": n["times_demoted"],
            })
        return out

    def get_lens_summary(self) -> dict:
        summary = {}
        for lens in LENS_NAMES:
            ln = [n for n in self.nets if n["lens"] == lens]
            summary[lens] = {
                "avg_nav": round(float(np.mean([n["nav"] for n in ln])), 6),
                "avg_confidence": round(float(np.mean([n["last_confidence"] for n in ln])), 4),
                "n_active": sum(1 for n in ln if n["mode"] == "active"),
                "avg_longevity": round(float(np.mean([n["longevity"] for n in ln])), 1),
            }
        return summary

    # ═══════════════════════════════════════════════════════════════
    # PERSISTENCE — survive restarts
    # ═══════════════════════════════════════════════════════════════

    def save_state(self) -> dict:
        """Serialize full net pool state to a JSON-safe dict."""
        nets_data = []
        for n in self.nets:
            net_state = {
                "name": n["name"],
                "lens": n["lens"],
                "slot": n["slot"],
                "mode": n["mode"],
                "nav": float(n["nav"]),
                "birth_nav": float(n["birth_nav"]),
                "birth_step": n["birth_step"],
                "generation": n["generation"],
                "train_steps": n["train_steps"],
                "rationale": n["rationale"],
                "total_return": float(n["total_return"]),
                "tick_count": n["tick_count"],
                "last_confidence": float(n["last_confidence"]),
                "times_promoted": n["times_promoted"],
                "times_demoted": n["times_demoted"],
                "longevity": n["longevity"],
                "max_longevity": n["max_longevity"],
                "longevity_collapsed": n["longevity_collapsed"],
                # Model weights
                "model_flat": n["model"].get_flat().tolist(),
                # Histories (convert deques to lists, numpy to lists)
                "alpha_history": list(n["alpha_history"]),
                "nav_hist": list(n["nav_hist"]),
                "longevity_history": list(n["longevity_history"]),
                # Replay buffer — essential for continued training
                "replay": [
                    {
                        "features": entry["features"].tolist(),
                        "heur_port": entry["heur_port"].tolist(),
                        "returns": entry["returns"].tolist(),
                    }
                    for entry in n["replay"]
                ],
            }
            nets_data.append(net_state)

        return {
            "version": 1,
            "step_count": self.step_count,
            "labels": self._labels.tolist(),
            "membership": self._membership.tolist(),
            "nets": nets_data,
        }

    def load_state(self, data: dict) -> bool:
        """Restore net pool from saved state. Returns True if successful."""
        if not data or data.get("version") != 1:
            print("[nets] no saved state or version mismatch — starting fresh")
            return False

        try:
            self.step_count = data["step_count"]
            self._labels = np.array(data["labels"], dtype=int)
            self._membership = np.array(data["membership"], dtype=np.float64)

            saved_nets = {n["name"]: n for n in data["nets"]}

            for net in self.nets:
                saved = saved_nets.get(net["name"])
                if not saved:
                    print(f"[nets] no saved state for {net['name']} — keeping fresh")
                    continue

                # Restore model weights
                flat = np.array(saved["model_flat"], dtype=np.float64)
                net["model"].set_flat(flat)

                # Restore metadata
                net["mode"] = saved["mode"]
                net["nav"] = saved["nav"]
                net["birth_nav"] = saved["birth_nav"]
                net["birth_step"] = saved["birth_step"]
                net["generation"] = saved["generation"]
                net["train_steps"] = saved["train_steps"]
                net["rationale"] = saved["rationale"]
                net["total_return"] = saved["total_return"]
                net["tick_count"] = saved["tick_count"]
                net["last_confidence"] = saved["last_confidence"]
                net["times_promoted"] = saved["times_promoted"]
                net["times_demoted"] = saved["times_demoted"]
                net["longevity"] = saved["longevity"]
                net["max_longevity"] = saved["max_longevity"]
                net["longevity_collapsed"] = saved["longevity_collapsed"]

                # Restore histories
                net["alpha_history"] = deque(saved.get("alpha_history", []),
                                              maxlen=NET_PROMOTE_WINDOW + 10)
                net["nav_hist"] = deque(saved.get("nav_hist", [net["nav"]]),
                                         maxlen=3000)
                net["longevity_history"] = deque(saved.get("longevity_history", []),
                                                  maxlen=200)

                # Restore replay buffer
                replay_data = saved.get("replay", [])
                net["replay"] = deque(maxlen=REPLAY_SIZE)
                for entry in replay_data:
                    net["replay"].append({
                        "features": np.array(entry["features"], dtype=np.float64),
                        "heur_port": np.array(entry["heur_port"], dtype=np.float64),
                        "returns": np.array(entry["returns"], dtype=np.float64),
                    })

            n_restored = sum(1 for n in self.nets if n["tick_count"] > 0)
            print(f"[nets] restored {n_restored}/12 nets, step_count={self.step_count}")
            return True

        except Exception as e:
            print(f"[nets] restore failed: {e} — starting fresh")
            import traceback
            traceback.print_exc()
            return False


def _train_net(net, labels, membership):
    replay = list(net["replay"])
    rng = np.random.RandomState(net["train_steps"] * 31 + 7)
    batch_idx = rng.choice(len(replay), min(BATCH_SIZE, len(replay)), replace=False)
    batch = [replay[i] for i in batch_idx]
    base_score = _evaluate_model(net["model"], batch, labels, membership)
    best_model, best_score = net["model"], base_score
    for c in range(N_CANDIDATES):
        candidate = net["model"].mutate(sigma=MUTATE_SIGMA, seed=net["train_steps"] * 1000 + c)
        score = _evaluate_model(candidate, batch, labels, membership)
        if score > best_score:
            best_model, best_score = candidate, score
    net["model"] = best_model
    net["last_loss"] = round(best_score - base_score, 8)
    net["train_steps"] += 1
