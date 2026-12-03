"""Unit tests for style JS divergence and Turing classifier metrics."""
import numpy as np
from rl_eval.style_metrics import (
    CLEAR_KEYS,
    compute_style_divergence,
    compute_turing_accuracy,
    js_divergence_base2,
)


def test_js_divergence_properties():
    p = np.array([10, 20, 30, 40], dtype=np.float64)
    q = np.array([40, 30, 20, 10], dtype=np.float64)
    assert js_divergence_base2(p, p) < 1e-12
    d = js_divergence_base2(p, q)
    assert 0.05 < d <= 1.0
    assert abs(d - js_divergence_base2(q, p)) < 1e-12


def test_turing_classifier_chance_vs_separable():
    rng = np.random.default_rng(42)
    a = rng.normal(0.0, 1.0, size=(80, 10))
    b_same = rng.normal(0.0, 1.0, size=(80, 10))
    b_diff = rng.normal(2.5, 1.0, size=(80, 10))
    acc_same = compute_turing_accuracy(a, b_same, seed=42)
    acc_diff = compute_turing_accuracy(a, b_diff, seed=42)
    assert 0.35 <= acc_same <= 0.65
    assert acc_diff > 0.95


def test_style_divergence_keys():
    base = {
        "hold_rate": 0.4,
        "clear_counts": np.ones(len(CLEAR_KEYS)),
        "well_counts": np.array([1, 1, 2, 5, 8, 10, 8, 3, 1, 1], dtype=float),
        "height_hist": np.ones(10),
        "b2b_hist": np.ones(6),
        "opener_col_hist": np.ones(10),
    }
    res = compute_style_divergence(base, base)
    assert res["js_core_mean"] < 1e-10
    assert res["js_all5_mean"] < 1e-10
