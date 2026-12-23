"""Loaders for published JWST/NIRSpec PRISM observations of TRAPPIST-1 b-e."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2

from .catalog import planet_catalog_depth_and_sigma
from .operators import build_contiguous_edges, edges_from_centers
from .paths import DEFAULT_PATHS

DREAMS_VISITS: tuple[tuple[str, str, str], ...] = (
    ("1", "2023-06-22", "T1e_2023-06-22_Espinoza003.txt"),
    ("2", "2023-06-28", "T1e_2023-06-28_Espinoza001.txt"),
    ("3", "2023-07-23", "T1e_2023-07-23_Espinoza104.txt"),
    ("4", "2023-10-28", "T1e_2023-10-28_Espinoza002.txt"),
)


def sha256_file(path: Path) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_espinoza_visit_txt(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Read a 5-column Espinoza et al. (2025) visit spectrum keeping finite bins."""
    rows: list[list[float]] = []
    n_nonfinite = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if "nan" in line.lower():
                n_nonfinite += 1
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"Expected 5 columns in {path}, found {len(fields)}."
            )
        vals = [float(item) for item in fields]
        if not all(np.isfinite(vals)):
            n_nonfinite += 1
            continue
        rows.append(vals)

    if not rows:
        raise ValueError(f"No finite rows found in {path}.")
    arr = np.asarray(rows, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 0])]
    wl_um = arr[:, 0]
    lo_edges = arr[:, 0] - arr[:, 1]
    hi_edges = arr[:, 0] + arr[:, 2]
    return wl_um, lo_edges, hi_edges, arr[:, 3], arr[:, 4], n_nonfinite


def load_trappist1e_dreams(
    obs_dir: Path | str | None = None,
    *,
    include_gp_benchmark: bool = True,
) -> dict[str, Any]:
    """Load the 4 JWST/NIRSpec PRISM visits of TRAPPIST-1e (Espinoza et al. 2025).

    Parameters
    ----------
    obs_dir : Path | str | None
        Directory containing ``T1e_*.txt`` and optionally ``gp-decontaminated/``.
        Defaults to ``DEFAULT_PATHS.observations_dir / 'trappist-1e'``.
    include_gp_benchmark : bool
        When ``True``, loads published FLATLINE GP benchmark products if present.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``wl_um (67,)``, ``edges_um (68,)``, ``y_ppm (4, 67)``,
        ``yerr_ppm (4, 67)``, dimensionless ``y_obs`` / ``yerr_obs``, visit metadata,
        and optional GP benchmark keys.
    """
    base_dir = (
        Path(obs_dir)
        if obs_dir is not None
        else DEFAULT_PATHS.observations_dir / "trappist-1e"
    )
    gp_dir = base_dir / "gp-decontaminated"

    wl_ref: np.ndarray | None = None
    edges_ref: np.ndarray | None = None
    y_ppm_list, yerr_ppm_list, nonfinite_counts = [], [], []
    visit_meta: list[dict[str, Any]] = []

    for vid, date, fname in DREAMS_VISITS:
        fpath = base_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing TRAPPIST-1e visit file: {fpath}. "
                "Verify that `data/observations/trappist-1e/` is complete."
            )
        wl_i, lo_i, hi_i, d_ppm, err_ppm, n_nan = _read_espinoza_visit_txt(
            fpath
        )
        edges_i = build_contiguous_edges(lo_i, hi_i)
        if wl_ref is None:
            wl_ref = wl_i
            edges_ref = edges_i
        elif not np.allclose(wl_i, wl_ref, atol=1e-6) or not np.allclose(
            edges_i, edges_ref, atol=1e-6
        ):
            raise ValueError(
                f"Wavelength grid in {fname} does not match Visit 1."
            )

        y_ppm_list.append(d_ppm)
        yerr_ppm_list.append(err_ppm)
        nonfinite_counts.append(n_nan)
        visit_meta.append(
            {
                "visit_id": vid,
                "date": date,
                "filename": fname,
                "n_nonfinite_omitted": n_nan,
            }
        )

    assert wl_ref is not None and edges_ref is not None
    y_ppm = np.vstack(y_ppm_list).astype(np.float64)
    yerr_ppm = np.vstack(yerr_ppm_list).astype(np.float64)

    result: dict[str, Any] = {
        "visits": visit_meta,
        "wl_um": wl_ref,
        "edges_um": edges_ref,
        "y_ppm": y_ppm,
        "yerr_ppm": yerr_ppm,
        "y_obs": (y_ppm * 1e-6).astype(np.float32),
        "yerr_obs": (yerr_ppm * 1e-6).astype(np.float32),
        "nonfinite_counts": nonfinite_counts,
        "has_gp_benchmark": False,
        "has_gp_posteriors": False,
        "data_dir": str(base_dir),
    }

    if include_gp_benchmark:
        comb_path = (
            gp_dir
            / "tspectra_decontaminated_corrected_flat_JWST-CLR-R10000.txt"
        )
        if comb_path.exists():
            comb_arr = np.loadtxt(comb_path, dtype=np.float64)
            if comb_arr.shape != (wl_ref.size, 3):
                raise ValueError(
                    f"Unexpected shape in {comb_path}: {comb_arr.shape}."
                )
            result["gp_comb_wl_um"] = comb_arr[:, 0]
            result["gp_comb_rel_ppm"] = comb_arr[:, 1]
            result["gp_comb_err_ppm"] = comb_arr[:, 2]
            result["has_gp_benchmark"] = True

        gp_prefix = (
            "data_multi_visit_espinoza_gp_"
            "FLATLINE-FLATLINEatmosphere_george_binned_posterior"
        )
        c_paths = [
            gp_dir / f"{gp_prefix}_contamination{v}.npy"
            for v in ("1", "2", "3", "4")
        ]
        s_paths = [
            gp_dir / f"{gp_prefix}_spectrum{v}.npy"
            for v in ("1", "2", "3", "4")
        ]
        if all(p.exists() for p in c_paths + s_paths):
            contam_all = np.stack([np.load(p) for p in c_paths], axis=0)
            spec_all = np.stack([np.load(p) for p in s_paths], axis=0)
            gp_eps_med = np.nanmedian(contam_all, axis=1)
            gp_eps_q16 = np.nanpercentile(contam_all, 16.0, axis=1)
            gp_eps_q84 = np.nanpercentile(contam_all, 84.0, axis=1)
            gp_spec_med_ppm = np.nanmedian(spec_all, axis=(1, 2))
            c_gp_abs_ppm = y_ppm / gp_eps_med
            c_gp_err_ppm = yerr_ppm / gp_eps_med
            result.update(
                {
                    "gp_eps_med": gp_eps_med,
                    "gp_eps_q16": gp_eps_q16,
                    "gp_eps_q84": gp_eps_q84,
                    "gp_spec_med_ppm": gp_spec_med_ppm,
                    "c_gp_abs_ppm": c_gp_abs_ppm,
                    "c_gp_err_ppm": c_gp_err_ppm,
                    "c_gp_rel_ppm": c_gp_abs_ppm - gp_spec_med_ppm[:, None],
                    "has_gp_posteriors": True,
                }
            )

    return result


def load_trappist1d_piaulet2025(
    csv_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load the two TRAPPIST-1d visits from Piaulet-Ghorayeb et al. (2025).

    csv_path selects a replacement Table B2 file; None uses the packaged data.
    The dictionary contains wavelength centers and edges in um, depths and
    asymmetric errors in ppm, and a symmetric error obtained by averaging the
    upper and lower errors. Visit arrays have shape (2, N). Reference depths,
    dates and file provenance are included.
    """
    path = (
        Path(csv_path)
        if csv_path is not None
        else DEFAULT_PATHS.observations_dir
        / "trappist-1d"
        / "T1d_2022-11-05_2022-11-09_PiauletGhorayeb2025_TableB2.csv"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Missing TRAPPIST-1d file: {path}. "
            "Verify that `data/observations/trappist-1d/` is complete."
        )

    visits_raw: dict[str, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            visits_raw.setdefault(row["visit_id"], []).append(row)

    visit_ids = sorted(visits_raw.keys())
    if visit_ids != ["visit1", "visit2"]:
        raise ValueError(f"Expected ['visit1', 'visit2'], found {visit_ids}.")

    lo_ref: np.ndarray | None = None
    hi_ref: np.ndarray | None = None
    dates: list[str] = []
    y_ppm_list, sp_list, sm_list = [], [], []

    for vid in visit_ids:
        rows = sorted(
            visits_raw[vid], key=lambda r: float(r["wavelength_min_um"])
        )
        lo = np.array(
            [float(r["wavelength_min_um"]) for r in rows], dtype=np.float64
        )
        hi = np.array(
            [float(r["wavelength_max_um"]) for r in rows], dtype=np.float64
        )
        if lo_ref is None:
            lo_ref, hi_ref = lo, hi
        elif not np.allclose(lo, lo_ref, atol=1e-6) or not np.allclose(
            hi, hi_ref, atol=1e-6
        ):
            raise ValueError(f"Mismatched bin edges in TRAPPIST-1d {vid}.")
        dates.append(str(rows[0]["visit_date"]))
        y_ppm_list.append(
            np.array([float(r["depth_ppm"]) for r in rows], dtype=np.float64)
        )
        sp_list.append(
            np.array(
                [float(r["sigma_plus_ppm"]) for r in rows], dtype=np.float64
            )
        )
        sm_list.append(
            np.array(
                [float(r["sigma_minus_ppm"]) for r in rows], dtype=np.float64
            )
        )

    assert lo_ref is not None and hi_ref is not None
    edges = build_contiguous_edges(lo_ref, hi_ref)
    wl_um = 0.5 * (edges[:-1] + edges[1:])
    y_ppm = np.vstack(y_ppm_list)
    sig_plus = np.vstack(sp_list)
    sig_minus = np.vstack(sm_list)
    # GENNIE accepts one uncertainty per bin; retain both published sides.
    sig_sym = 0.5 * (sig_plus + sig_minus)
    sig_max = np.maximum(sig_plus, sig_minus)
    d_ref, sigma_d_ref, _ = planet_catalog_depth_and_sigma("d")

    return {
        "study": "Piaulet-Ghorayeb et al. (2025, arXiv:2508.08416, Table B2)",
        "source_path": str(path),
        "source_sha256": sha256_file(path),
        "dates_utc": dates,
        "wl_um": wl_um,
        "edges_um": edges,
        "y_ppm": y_ppm,
        "err_plus_ppm": sig_plus,
        "err_minus_ppm": sig_minus,
        "err_sym_ppm": sig_sym,
        "err_max_ppm": sig_max,
        "y_obs": (y_ppm * 1e-6).astype(np.float32),
        "yerr_obs": (sig_sym * 1e-6).astype(np.float32),
        "d_ref_ppm": d_ref * 1e6,
        "sigma_d_ref_ppm": sigma_d_ref * 1e6,
    }


def load_trappist1bc_rathcke2025(
    planet: str,
    txt_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load the back-to-back TRAPPIST-1b or 1c spectrum from Rathcke et al.

    planet selects b or c; txt_path optionally overrides the packaged file.
    The dictionary contains wavelength centers and inferred contiguous edges
    in um, depth and error arrays of shape (1, N) in ppm, catalog reference
    depth and its error, and source provenance. When two error columns exist,
    their mean is used. Input depths stored as fractions are converted to ppm.
    """
    p_key = planet.strip().lower()
    if p_key not in ("b", "c"):
        raise ValueError(f"Invalid planet {planet!r}; expected 'b' or 'c'.")

    default_file = (
        DEFAULT_PATHS.observations_dir
        / f"trappist-1{p_key}"
        / f"T1{p_key}_2024-07-09_Rathcke2025_PRISM.txt"
    )
    path = Path(txt_path) if txt_path is not None else default_file
    if not path.exists():
        raise FileNotFoundError(
            f"Missing TRAPPIST-1{p_key} file: {path}. "
            f"Verify that `data/observations/trappist-1{p_key}/` is complete."
        )

    rows = np.loadtxt(path, dtype=np.float64, delimiter=",")
    if rows.ndim != 2 or rows.shape[1] < 3:
        raise ValueError(
            f"Expected >= 3 numeric columns in {path}, "
            f"found shape {rows.shape}."
        )
    rows = rows[np.argsort(rows[:, 0])]
    wl_um = rows[:, 0]
    y_ppm = rows[:, 1]
    err_ppm = (
        0.5 * (rows[:, 2] + rows[:, 3]) if rows.shape[1] >= 4 else rows[:, 2]
    )
    if np.median(np.abs(y_ppm)) < 1.0:
        # Convert dimensionless depths to ppm when files are stored as (R_p/R_*)^2.
        y_ppm = y_ppm * 1e6
        err_ppm = err_ppm * 1e6

    # The published file provides centers; infer the missing bin boundaries.
    edges = edges_from_centers(wl_um)
    d_ref, sigma_d_ref, _ = planet_catalog_depth_and_sigma(p_key)
    return {
        "planet": p_key,
        "study": "Rathcke et al. (2025, Zenodo 10.5281/zenodo.14644472)",
        "source_path": str(path),
        "source_sha256": sha256_file(path),
        "wl_um": wl_um,
        "edges_um": edges,
        "y_ppm": y_ppm[None, :],
        "err_ppm": err_ppm[None, :],
        "y_obs": (y_ppm[None, :] * 1e-6).astype(np.float32),
        "yerr_obs": (err_ppm[None, :] * 1e-6).astype(np.float32),
        "d_ref_ppm": d_ref * 1e6,
        "sigma_d_ref_ppm": sigma_d_ref * 1e6,
    }


def combine_two_visits(
    y_2xn: np.ndarray,
    err_2xn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine two visits using equal and inverse-variance weights.

    y_2xn and err_2xn have shape (2, N) and use the same units. Return four
    arrays (N,): equal-weighted values and errors, then inverse-variance values
    and errors. The error expressions treat visits as independent.
    """
    y = np.asarray(y_2xn, dtype=np.float64)
    e = np.maximum(np.asarray(err_2xn, dtype=np.float64), 1e-12)
    y_eq = 0.5 * (y[0] + y[1])
    e_eq = 0.5 * np.sqrt(e[0] ** 2 + e[1] ** 2)
    w = 1.0 / (e**2)
    y_ivw = np.sum(w * y, axis=0) / np.sum(w, axis=0)
    e_ivw = np.sqrt(1.0 / np.sum(w, axis=0))
    return y_eq, e_eq, y_ivw, e_ivw


def compute_intervisit_metrics(
    y_2xn: np.ndarray,
    err_2xn: np.ndarray,
    wl_um: np.ndarray,
) -> dict[str, float]:
    """Compute Visit 2 minus Visit 1 statistics for two spectra.

    y_2xn and err_2xn are depths and errors in ppm with shape (2, N); wl_um
    contains the N wavelength centers. Return the weighted mean difference,
    unweighted mean below 1 um, reduced chi-square against zero and its
    p-value. Difference errors are combined in quadrature across visits.
    """
    diff = np.asarray(y_2xn[1] - y_2xn[0], dtype=np.float64)
    sig = np.maximum(np.sqrt(err_2xn[0] ** 2 + err_2xn[1] ** 2), 1e-12)
    w = 1.0 / (sig**2)
    mean_diff = float(np.sum(w * diff) / np.sum(w))
    dof = int(diff.size)
    chi2_zero = float(np.sum((diff / sig) ** 2))
    blue_mask = np.asarray(wl_um, dtype=np.float64) < 1.0
    return {
        "weighted_mean_v2_minus_v1_ppm": mean_diff,
        "blue_mean_v2_minus_v1_ppm": (
            float(np.mean(diff[blue_mask])) if np.any(blue_mask) else 0.0
        ),
        "chi2_nu_zero": chi2_zero / max(dof, 1),
        "p_value_zero": float(chi2.sf(chi2_zero, dof)),
    }


def compute_binning_scatter_ppm(
    values_ppm: np.ndarray,
    group_sizes: np.ndarray | list[int],
) -> np.ndarray:
    """Compute non-overlapping grouped-mean scatter ``s_X(m)`` in ppm (Allan-like check)."""
    arr = np.asarray(values_ppm, dtype=np.float64)
    out = []
    for m in group_sizes:
        m_int = int(m)
        n_groups = arr.size // m_int
        if n_groups < 2:
            out.append(float("nan"))
            continue
        reshaped = (
            arr[: n_groups * m_int].reshape(n_groups, m_int).mean(axis=1)
        )
        out.append(float(np.std(reshaped, ddof=1)))
    return np.asarray(out, dtype=np.float64)
