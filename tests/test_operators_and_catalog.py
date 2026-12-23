"""Unit tests for spectral operators, effective factors, and TRAPPIST-1 catalog values."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gennie.catalog import (
    D_REF_TRAPPIST1E,
    TRAPPIST1_PLANETS,
    geometric_transit_depth,
    planet_catalog_depth_and_sigma,
)
from gennie.operators import (
    bin_mean,
    build_log_grid,
    build_rebin_matrix,
    inverse_variance_combine,
    project_effective_factor_torch,
)


def test_rebin_matrix_conserves_constant_spectrum() -> None:
    """Boxcar rebin weights must sum to 1 and preserve constant transit depths."""
    _, edges_src = build_log_grid(500, (0.6, 5.3))
    _, edges_dst = build_log_grid(67, (0.6, 5.3))
    mat = build_rebin_matrix(edges_src, edges_dst)
    assert mat.shape == (67, 500)
    np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-5)
    const = np.full(500, 5012.0, dtype=np.float64)
    np.testing.assert_allclose(mat @ const, 5012.0, atol=1e-4)


def test_bin_mean_refuses_extrapolation() -> None:
    """bin_mean must raise ValueError when destination bins exceed source coverage."""
    wl = np.linspace(1.0, 2.0, 50)
    vals = np.ones_like(wl)
    with pytest.raises(ValueError):
        bin_mean(wl, vals, np.array([0.8, 1.5, 2.1]))


def test_effective_factor_differs_from_naive_average() -> None:
    """Effective factor equals ratio of integrated product to integrated clean depth."""
    _, edges_500 = build_log_grid(500, (0.6, 5.3))
    _, edges_25 = build_log_grid(25, (0.6, 5.3))
    rebin = torch.as_tensor(
        build_rebin_matrix(edges_500, edges_25), dtype=torch.float32
    )

    p_500 = torch.linspace(0.004, 0.008, 500).unsqueeze(0)
    eps_500 = torch.linspace(0.85, 1.15, 500).view(1, 1, 500)
    eff = project_effective_factor_torch(p_500, eps_500, rebin)
    naive = torch.matmul(eps_500, rebin.t())
    assert eff.shape == (1, 1, 25)
    assert not torch.allclose(eff, naive, atol=1e-6)


def test_inverse_variance_combine_analytical() -> None:
    """Weighted average of two identical measurements reduces variance by half."""
    vals = np.array([[5000.0, 5020.0], [5000.0, 5020.0]])
    errs = np.array([[100.0, 200.0], [100.0, 200.0]])
    comb, sig = inverse_variance_combine(vals, errs)
    np.testing.assert_allclose(comb, [5000.0, 5020.0], atol=1e-9)
    np.testing.assert_allclose(
        sig, [100.0 / np.sqrt(2.0), 200.0 / np.sqrt(2.0)], atol=1e-9
    )


def test_trappist1_catalog_agol2021_values() -> None:
    """Verify published Agol et al. (2021) depths and geometric helper consistency."""
    assert set(TRAPPIST1_PLANETS.keys()) == {"b", "c", "d", "e", "f", "g", "h"}
    d_e, sig_e, rel_e = planet_catalog_depth_and_sigma("e")
    assert np.isclose(d_e * 1e6, 5012.0)
    assert np.isclose(sig_e * 1e6, 78.0)
    assert np.isclose(rel_e, 78.0 / 5012.0)
    assert np.isclose(
        D_REF_TRAPPIST1E, geometric_transit_depth(0.920), rtol=1e-9
    )
