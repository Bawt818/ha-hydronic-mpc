"""Tests for pure-Python linear algebra routines."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.linalg import eye, mat_inv, mat_mul, mat_vec, transpose  # noqa: E402


def test_mat_mul_and_transpose():
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
    res = mat_mul(a, b)
    np.testing.assert_allclose(res, np.array(a) @ np.array(b), atol=1e-12)
    np.testing.assert_allclose(transpose(a), np.array(a).T, atol=1e-12)
    np.testing.assert_allclose(mat_vec(a, [1.0, 0.5, -1.0]), np.array(a) @ np.array([1.0, 0.5, -1.0]))


def test_mat_inv_matches_numpy():
    rng = np.random.default_rng(42)
    m = rng.normal(size=(15, 15))
    spd = m @ m.T + 0.1 * np.eye(15)
    inv_py = np.array(mat_inv(spd.tolist()))
    inv_np = np.linalg.inv(spd)
    np.testing.assert_allclose(inv_py, inv_np, atol=1e-9)


def test_mat_inv_near_singular_stability():
    # Rank-deficient matrix should not raise ZeroDivisionError thanks to jitter
    a = [[1.0, 1.0], [1.0, 1.0]]
    inv_a = mat_inv(a, jitter=1e-9)
    assert len(inv_a) == 2
    assert len(inv_a[0]) == 2
    id_5 = eye(5, 1.0)
    np.testing.assert_allclose(mat_inv(id_5), id_5, atol=1e-12)
