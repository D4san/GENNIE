"""End-to-end inference API tests, JWST loader checks, and CSV parity verification."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gennie import (
    DEFAULT_PATHS,
    decontaminate_campaign,
    load_gennie,
    load_trappist1bc_rathcke2025,
    load_trappist1d_piaulet2025,
    load_trappist1e_dreams,
    planet_catalog_depth_and_sigma,
)
from gennie.operators import flat_spectrum_stats


def _load_decontaminated_csv(name: str) -> np.ndarray:
    path = DEFAULT_PATHS.decontaminated_dir / name
    return np.loadtxt(
        path, delimiter=",", comments="#", skiprows=0, dtype=np.float64
    )


def test_weights_verify_script() -> None:
    """scripts/download_weights.py --verify-only must succeed on staged weights."""
    if not DEFAULT_PATHS.model_path.exists():
        pytest.skip("Frozen checkpoint not staged locally.")
    script = DEFAULT_PATHS.root / "scripts" / "download_weights.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--verify-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "OK" in proc.stdout


def test_all_jwst_observations_load() -> None:
    """All four published JWST/NIRSpec PRISM datasets must load cleanly."""
    t1b = load_trappist1bc_rathcke2025("b")
    t1c = load_trappist1bc_rathcke2025("c")
    t1d = load_trappist1d_piaulet2025()
    t1e = load_trappist1e_dreams(include_gp_benchmark=True)

    assert t1b["y_ppm"].shape == (1, 362)
    assert t1c["y_ppm"].shape == (1, 362)
    assert t1d["y_ppm"].shape == (2, 24)
    assert t1e["y_ppm"].shape == (4, 67)
    assert t1e["has_gp_benchmark"] is True
    assert t1e["has_gp_posteriors"] is False


def test_decontaminated_csvs_schema_and_stats() -> None:
    """One uniform CSV per planet must exist with finite values and expected chi2_nu."""
    expected = {
        "trappist1b_gennie.csv": (362, 1.201),
        "trappist1c_gennie.csv": (362, 1.082),
        "trappist1d_gennie.csv": (24, 1.216),
        "trappist1e_gennie.csv": (67, 1.022),
    }
    for fname, (n_bins, expected_chi2) in expected.items():
        path = DEFAULT_PATHS.decontaminated_dir / fname
        assert path.exists(), f"Missing {path}"
        # Skip comment lines and CSV column header row safely.
        rows = [
            ln.strip()
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert rows[0] == "wavelength_um,half_width_um,depth_ppm,sigma_tot_ppm"
        data = np.loadtxt(rows[1:], delimiter=",", dtype=np.float64)
        assert data.shape == (n_bins, 4)
        assert np.all(np.isfinite(data))
        assert np.all(data[:, 1] > 0.0)
        assert np.all(data[:, 3] > 0.0)
        st = flat_spectrum_stats(data[:, 2], data[:, 3])
        assert (
            abs(st["chi2_nu"] - expected_chi2) < 0.01
        ), f"{fname}: got {st['chi2_nu']:.4f}"


def test_trappist1e_decontamination_parity_and_export(tmp_path: Path) -> None:
    """Verify exact native bypass identity, POSEIDON export, and CSV parity."""
    if not DEFAULT_PATHS.model_path.exists():
        pytest.skip("Frozen checkpoint not staged locally.")
    dreams = load_trappist1e_dreams(include_gp_benchmark=False)
    d_ref, sig_dref, _ = planet_catalog_depth_and_sigma("e")
    model, stats, _ = load_gennie(DEFAULT_PATHS.model_path)

    res = decontaminate_campaign(
        model,
        stats,
        wl_um=dreams["wl_um"],
        edges_um=dreams["edges_um"],
        y_ppm=dreams["y_ppm"],
        yerr_ppm=dreams["yerr_ppm"],
        d_ref_ppm=d_ref * 1e6,
        sigma_d_ref_ppm=sig_dref * 1e6,
        n_mc_epistemic=40,
        n_mc_aleatoric=30,
        seed=20261124,
    )

    assert res.c_ppm.shape == (4, 67)
    assert res.c_combined_ppm.shape == (67,)
    assert res.p_hat_500_ppm.shape == (500,)

    # Exact native-bin bypass identity (float32 rounding at ~5000 ppm).
    rebuilt = (res.y_obs_ppm - res.b_hat_ppm[:, None]) / res.eps_eff
    assert np.max(np.abs(res.c_ppm - rebuilt)) < 1e-3

    # Round-trip POSEIDON .dat export.
    dat_path = res.export_poseidon_dat(tmp_path / "trappist1e_test.dat")
    arr = np.loadtxt(dat_path, dtype=np.float64)
    assert arr.shape == (67, 4)
    np.testing.assert_allclose(arr[:, 0], dreams["wl_um"], atol=1e-7)
    np.testing.assert_allclose(arr[:, 2] * 1e6, res.c_combined_ppm, atol=1e-4)

    # Parity vs. archived 1000-MC TRAPPIST-1e CSV (small variance from MC pass count).
    csv_path = DEFAULT_PATHS.decontaminated_dir / "trappist1e_gennie.csv"
    rows = [
        ln.strip()
        for ln in csv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    ref = np.loadtxt(rows[1:], delimiter=",", dtype=np.float64)
    ref_st = flat_spectrum_stats(ref[:, 2], ref[:, 3])
    assert abs(res.flat_combined_tot["mean_ppm"] - ref_st["mean_ppm"]) < 5.0
    assert abs(res.flat_combined_tot["chi2_nu"] - ref_st["chi2_nu"]) < 0.03
    assert np.max(np.abs(res.c_combined_ppm - ref[:, 2])) < 15.0
