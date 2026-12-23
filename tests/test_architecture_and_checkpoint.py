"""Tests for GENNIENet architecture invariants and frozen checkpoint loading."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gennie.architecture import GENNIENet, load_gennie_model, prepare_tokens
from gennie.operators import build_log_grid
from gennie.paths import DEFAULT_PATHS


def test_gennie_param_and_tensor_counts() -> None:
    """Frozen GENNIENet architecture has 27,154,571 parameters and 130 state tensors."""
    model = GENNIENet()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 27_154_571
    assert len(model.state_dict()) == 130


def test_visit_permutation_equivariance() -> None:
    """Reordering visits permutes per-visit outputs identically and leaves P invariant."""
    torch.manual_seed(0)
    model = GENNIENet()
    model.eval()
    x = torch.randn(1, 4, 24, 4)
    l_ref = torch.zeros(1, 1)
    u_ref = torch.zeros(1, 1)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    with torch.no_grad():
        out_orig = model(x, l_ref, u_ref)
        out_perm = model(x[:, perm], l_ref, u_ref)

    torch.testing.assert_close(
        out_orig["f_p"], out_perm["f_p"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out_orig["f_eps"][:, perm], out_perm["f_eps"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out_orig["f_b"][:, perm], out_perm["f_b"], atol=1e-5, rtol=1e-5
    )


def test_prepare_tokens_preserves_negative_depths_linearly() -> None:
    """Noisy negative transit depths must remain strictly linear (never clipped)."""
    wl, edges = build_log_grid(10, (0.6, 5.3))
    y_obs = np.full((1, 2, 10), 0.005, dtype=np.float64)
    y_obs[0, 0, 0] = -0.001
    y_obs[0, 0, 1] = -0.002
    y_err = np.full((1, 2, 10), 0.0005, dtype=np.float64)
    stats = {
        "mu_ln_dlam": -3.0,
        "s_ln_dlam": 1.0,
        "mu_r_lin": 0.0,
        "s_r_lin": 0.1,
        "mu_ln_sig_rel": -3.0,
        "s_ln_sig_rel": 1.0,
        "u_sig_mode": "log",
        "u_sig_log_eps": 1e-4,
        "mu_lref": -5.3,
        "s_lref": 0.3,
        "mu_u_ref": 0.0,
        "s_u_ref": 0.015,
    }
    tokens, _, _ = prepare_tokens(wl, edges, y_obs, y_err, stats, d_ref=0.005)
    r_neg1 = tokens[0, 0, 0, 2]
    r_neg2 = tokens[0, 0, 1, 2]
    r_pos = tokens[0, 0, 2, 2]
    assert np.isfinite(tokens).all()
    assert r_neg2 < r_neg1 < r_pos
    np.testing.assert_allclose(r_neg1 - r_neg2, 2.0, atol=1e-5)


def test_checkpoint_strict_load_when_staged() -> None:
    """Staged frozen checkpoint must load strictly with expected metadata."""
    if not DEFAULT_PATHS.model_path.exists():
        pytest.skip("Frozen checkpoint not staged locally.")
    model, stats, ckpt = load_gennie_model(
        DEFAULT_PATHS.model_path, device="cpu"
    )
    assert len(model.state_dict()) == 130
    assert int(ckpt["best_epoch"]) == 25
    assert stats["u_sig_mode"] == "log"
