"""
File: lenses.py
Role: Cluster-level feature transforms for the neural nets.
      Each lens emphasizes different market structure aspects.
Depends on: numpy
Used by: nets.py
Writes persistent state: no
Calls LLM: no
"""

from __future__ import annotations

import numpy as np

from config import N_CLUSTERS

LENS_DIM = 42  # 5 clusters × 6 features + 9 global + 3 spare


def _pack_global(g: dict) -> np.ndarray:
    return np.array([
        g.get("stab_short", 0.5),
        g.get("stab_long", 0.5),
        g.get("stab_accel", 0.0) * 50,
        g.get("cross_agreement", 0.5),
        g.get("n_stable", 0) / 30,
        g.get("n_unstable", 0) / 30,
        g.get("mean_membership", 0.5),
        g.get("regime_health", 0.5),
        1.0 if g.get("has_long") else 0.0,
    ], dtype=np.float64)


def _cluster_features(clusters: list[dict], emphasis: str) -> list[float]:
    feats = []
    for c in clusters:
        ss = c.get("stab_short", 0.5)
        sl = c.get("stab_long", 0.5)
        ds = c.get("delta_short", 0)
        cx = c.get("cross", 0.5)
        mm = c.get("membership", 0.5)
        an = c.get("anomaly", 0.5)
        if emphasis == "momentum":
            feats.extend([ss * 5, cx * 3, mm * 2, ds * -10, sl * 2, an * -3])
        elif emphasis == "stability":
            feats.extend([ss * 8, sl * 8, cx * 5, mm * 3, ds * -5, an * -5])
        elif emphasis == "divergence":
            feats.extend([an * 10, ds * 15, (1 - cx) * 8, (1 - ss) * 5, mm * -3, sl * 2])
        elif emphasis == "coherence":
            feats.extend([(ss - 0.5) * 10, (sl - 0.5) * 10, cx * 5, mm * 5, ds * -5, an * -5])
    return feats


def apply_lens(name: str, fp_result: dict, glob: dict) -> np.ndarray:
    """Apply named lens. Returns (LENS_DIM,) feature vector."""
    clusters = fp_result.get("clusters", [])
    while len(clusters) < N_CLUSTERS:
        clusters.append({"stab_short": 0.5, "stab_long": 0.5,
                         "delta_short": 0, "cross": 0.5,
                         "membership": 0, "anomaly": 1})
    cf = _cluster_features(clusters[:N_CLUSTERS], name)
    gf = _pack_global(glob)
    raw = np.concatenate([np.array(cf, dtype=np.float64), gf])
    if len(raw) >= LENS_DIM:
        return raw[:LENS_DIM].astype(np.float32)
    return np.pad(raw, (0, LENS_DIM - len(raw))).astype(np.float32)


LENS_NAMES = ["momentum", "stability", "divergence", "coherence"]
