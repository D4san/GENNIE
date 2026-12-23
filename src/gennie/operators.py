"""Spectral binning, native integration operators, and statistical helpers."""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats as scipy_stats

from .catalog import WL_BOUNDS_UM_DEFAULT


def spectral_bins(
    bounds_um: tuple[float, float] = WL_BOUNDS_UM_DEFAULT,
    bins: int = 500,
    spacing: str = "log",
) -> tuple[np.ndarray, np.ndarray]:
    """Construct bin centers and edges over a positive wavelength interval.

    Parameters
    ----------
    bounds_um : tuple[float, float]
        Wavelength interval ``(lambda_min, lambda_max)`` in micrometers.
    bins : int
        Number of contiguous spectral bins ``N >= 1``.
    spacing : str
        Either ``"log"`` (constant resolving power) or ``"linear"``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(wavelength_um (N,), edges_um (N + 1,))`` in ``float64``.
    """
    lo, hi = np.asarray(bounds_um, dtype=np.float64)
    if not np.isfinite([lo, hi]).all() or not 0.0 < lo < hi:
        raise ValueError(
            "Wavelength bounds must be finite, positive, and increasing."
        )
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("Number of bins must be a positive integer.")
    if spacing == "log":
        edges = np.geomspace(lo, hi, int(bins) + 1)
        wavelength = np.sqrt(edges[:-1] * edges[1:])
    elif spacing == "linear":
        edges = np.linspace(lo, hi, int(bins) + 1)
        wavelength = 0.5 * (edges[:-1] + edges[1:])
    else:
        raise ValueError(
            f"Unsupported spacing {spacing!r}; use 'log' or 'linear'."
        )
    return wavelength, edges


def build_log_grid(
    n_bins: int,
    bounds_um: tuple[float, float] = WL_BOUNDS_UM_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a log-spaced wavelength grid with geometric bin centers.

    Parameters
    ----------
    n_bins : int
        Number of spectral bins ``N``.
    bounds_um : tuple[float, float]
        Wavelength interval ``(min_um, max_um)`` in micrometers.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(wl_um (N,), edges_um (N + 1,))`` in ``float64``.
    """
    return spectral_bins(bounds_um=bounds_um, bins=int(n_bins), spacing="log")


def bin_mean(
    wavelength_um: np.ndarray,
    values: np.ndarray,
    edges_um: np.ndarray,
) -> np.ndarray:
    """Integrate a piecewise-linear spectrum exactly over target boxcar bins.

    Parameters
    ----------
    wavelength_um : np.ndarray
        Strictly increasing source wavelength grid ``(N_src,)`` in micrometers.
    values : np.ndarray
        Finite spectrum values ``(N_src,)`` (depths, fluxes, or products).
    edges_um : np.ndarray
        Strictly increasing destination bin edges ``(N_dst + 1,)`` in micrometers.

    Returns
    -------
    np.ndarray
        Boxcar-averaged values ``(N_dst,)`` in ``float64``.
    """
    wave = np.asarray(wavelength_um, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges_um, dtype=np.float64)
    if (
        wave.ndim != 1
        or wave.size < 2
        or vals.shape != wave.shape
        or edges.ndim != 1
        or edges.size < 2
    ):
        raise ValueError("Incompatible 1D arrays for bin_mean.")
    if (
        not np.isfinite(wave).all()
        or not np.isfinite(vals).all()
        or not np.isfinite(edges).all()
        or np.any(np.diff(wave) <= 0.0)
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError(
            "Wavelengths and bin edges must be finite and strictly increasing."
        )
    if edges[0] < wave[0] or edges[-1] > wave[-1]:
        raise ValueError(
            "Target bins exceed source wavelength support; extrapolation refused."
        )

    dx = np.diff(wave)
    area = np.concatenate(
        ([0.0], np.cumsum(0.5 * (vals[:-1] + vals[1:]) * dx))
    )
    index = np.clip(
        np.searchsorted(wave, edges, side="right") - 1, 0, wave.size - 2
    )
    dist = edges - wave[index]
    slope = (vals[index + 1] - vals[index]) / dx[index]
    primitive = area[index] + vals[index] * dist + 0.5 * slope * dist**2
    return np.diff(primitive) / np.diff(edges)


def build_rebin_matrix(
    edges_src_um: np.ndarray,
    edges_dst_um: np.ndarray,
) -> np.ndarray:
    """Build exact overlap-weighted projection matrix ``(N_dst, N_src)``.

    Supports both contiguous 1D destination edges ``(N_dst + 1,)`` and explicit
    2D per-bin intervals ``(N_dst, 2)`` ``[lo_um, hi_um]`` (e.g., gapped bins).

    Parameters
    ----------
    edges_src_um : np.ndarray
        Strictly increasing contiguous source edges ``(N_src + 1,)`` in micrometers.
    edges_dst_um : np.ndarray
        Destination edges ``(N_dst + 1,)`` or explicit bounds ``(N_dst, 2)`` in micrometers.

    Returns
    -------
    np.ndarray
        Row-normalized boxcar integration weights ``(N_dst, N_src)`` in ``float32``.
    """
    src = np.asarray(edges_src_um, dtype=np.float64)
    if src.ndim != 1 or src.size < 2 or np.any(np.diff(src) <= 0.0):
        raise ValueError(
            "Source bin edges must be 1D and strictly increasing."
        )

    dst = np.asarray(edges_dst_um, dtype=np.float64)
    if dst.ndim == 1:
        if dst.size < 2 or np.any(np.diff(dst) <= 0.0):
            raise ValueError(
                "Destination bin edges must be 1D and strictly increasing."
            )
        dst_lo = dst[:-1, None]
        dst_hi = dst[1:, None]
    elif dst.ndim == 2 and dst.shape[1] == 2:
        dst_lo = dst[:, 0:1]
        dst_hi = dst[:, 1:2]
        if np.any(dst_hi <= dst_lo):
            raise ValueError(
                "Each destination bin interval must satisfy hi > lo."
            )
    else:
        raise ValueError("edges_dst_um must have shape (N + 1,) or (N, 2).")

    left = np.maximum(dst_lo, src[None, :-1])
    right = np.minimum(dst_hi, src[None, 1:])
    overlap = np.maximum(0.0, right - left)
    widths = dst_hi - dst_lo
    weights = overlap / widths
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError(
            "Destination bins exceed source wavelength support; weights do not sum to 1."
        )
    return weights.astype(np.float32)


def rebin_spectra(
    values_src: np.ndarray,
    edges_src_um: np.ndarray,
    n_dst_bins: int,
    bounds_um: tuple[float, float] = WL_BOUNDS_UM_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebin spectra from source bins onto a logarithmic wavelength grid.

    values_src has shape (B, N_src), edges_src_um describes the source bins,
    and n_dst_bins and bounds_um define the destination grid in micrometers.
    Return the rebinned spectra, destination centers and destination edges.
    """
    wl_dst, edges_dst = build_log_grid(n_dst_bins, bounds_um)
    arr = np.asarray(values_src, dtype=np.float32)
    if arr.shape[-1] == n_dst_bins and np.allclose(
        edges_src_um, edges_dst, rtol=1e-7, atol=1e-12
    ):
        return arr.copy(), wl_dst, edges_dst
    mat = build_rebin_matrix(edges_src_um, edges_dst)
    return arr @ mat.T, wl_dst, edges_dst


def edges_from_centers(wl_um: np.ndarray) -> np.ndarray:
    """Build contiguous edges ``(N + 1,)`` from strictly increasing bin centers."""
    wl = np.asarray(wl_um, dtype=np.float64)
    if wl.ndim != 1 or wl.size < 2 or np.any(np.diff(wl) <= 0.0):
        raise ValueError(
            "wl_um must be 1D with at least 2 strictly increasing centers."
        )
    mid = 0.5 * (wl[:-1] + wl[1:])
    first = wl[0] - 0.5 * (wl[1] - wl[0])
    last = wl[-1] + 0.5 * (wl[-1] - wl[-2])
    edges = np.concatenate([[first], mid, [last]])
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Derived bin edges are not strictly increasing.")
    return edges


def build_contiguous_edges(
    lo_edges: np.ndarray,
    hi_edges: np.ndarray,
    max_rounding_gap_um: float = 5e-4,
) -> np.ndarray:
    """Build contiguous edges ``(N + 1,)`` from rounded ``[lo_i, hi_i]`` intervals."""
    lo = np.asarray(lo_edges, dtype=np.float64)
    hi = np.asarray(hi_edges, dtype=np.float64)
    gaps = np.abs(lo[1:] - hi[:-1])
    if np.any(gaps > max_rounding_gap_um):
        raise ValueError(
            f"Gaps between consecutive bins ({float(np.max(gaps)):.6f} um) "
            "exceed tolerance."
        )
    edges = np.concatenate([[lo[0]], 0.5 * (hi[:-1] + lo[1:]), [hi[-1]]])
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Contiguous bin edges are not strictly increasing.")
    return edges


def project_effective_factor_torch(
    p_hat_500: torch.Tensor,
    eps_hat_500: torch.Tensor,
    rebin_w: torch.Tensor,
) -> torch.Tensor:
    """Compute effective chromatic factor ``R(P_hat * eps_hat) / R(P_hat)``.

    Parameters
    ----------
    p_hat_500 : torch.Tensor
        Auxiliary planetary depth spectrum on the 500-point grid ``(B, 500)``.
    eps_hat_500 : torch.Tensor
        Chromatic stellar contamination factor on the 500-point grid ``(B, J, 500)``.
    rebin_w : torch.Tensor
        Exact boxcar projection matrix ``(N, 500)``.

    Returns
    -------
    torch.Tensor
        Effective bin-integrated contamination factor ``(B, J, N)``.
    """
    # Rebin the product first: the effective factor is weighted by P_hat.
    p_3d = p_hat_500.unsqueeze(1)  # (B, 1, 500)
    prod_500 = p_3d * eps_hat_500  # (B, J, 500)
    p_proj = torch.matmul(p_3d, rebin_w.t())  # (B, 1, N)
    prod_proj = torch.matmul(prod_500, rebin_w.t())  # (B, J, N)
    return prod_proj / torch.clamp(p_proj, min=1e-12)


def inverse_variance_combine(
    values: np.ndarray,
    errors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine multi-visit spectra using inverse-variance weights.

    values and errors have shape (J, N), use the same units, and contain one
    row per visit. Return combined values and marginal standard errors, each
    of shape (N,). The error formula treats visits as independent and does not
    represent covariance between visits or wavelength bins.
    """
    vals = np.asarray(values, dtype=np.float64)
    errs = np.maximum(np.asarray(errors, dtype=np.float64), 1e-12)
    weights = 1.0 / (errs**2)
    w_sum = np.sum(weights, axis=0)
    combined = np.sum(weights * vals, axis=0) / w_sum
    combined_err = np.sqrt(1.0 / w_sum)
    return combined, combined_err


def flat_spectrum_stats(
    values: np.ndarray,
    errors: np.ndarray,
    *,
    is_fraction: bool = False,
    d_ref_ppm: float | None = None,
) -> dict[str, float]:
    """Compute weighted mean, reduced chi-squared, and p-value vs. a constant depth.

    Parameters
    ----------
    values, errors : np.ndarray
        1D spectrum and 1-sigma uncertainties ``(N,)`` in ppm (or dimensionless fraction
        when ``is_fraction=True``).
    is_fraction : bool
        If ``True``, input values and errors are dimensionless and converted to ppm in output.
    d_ref_ppm : float | None
        Optional fixed catalog reference depth in ppm to also evaluate ``chi2_nu_ref``.

    Returns
    -------
    dict[str, float]
        Dictionary with ``mean_ppm``, ``chi2_nu``, ``p_value``, ``dof``, and optionally
        ``chi2_nu_ref`` and ``p_value_ref``.
    """
    scale = 1e6 if is_fraction else 1.0
    y = np.asarray(values, dtype=np.float64) * scale
    e = np.maximum(np.asarray(errors, dtype=np.float64) * scale, 1e-12)
    w = 1.0 / (e**2)
    mu = float(np.sum(w * y) / np.sum(w))
    dof = max(int(y.size) - 1, 1)
    chi2_val = float(np.sum(((y - mu) / e) ** 2))
    out: dict[str, float] = {
        "mean_ppm": mu,
        "chi2_nu": chi2_val / dof,
        "p_value": float(scipy_stats.chi2.sf(chi2_val, dof)),
        "dof": float(dof),
    }
    if d_ref_ppm is not None:
        dof_ref = max(int(y.size), 1)
        chi2_ref = float(np.sum(((y - float(d_ref_ppm)) / e) ** 2))
        out["chi2_nu_ref"] = chi2_ref / dof_ref
        out["p_value_ref"] = float(scipy_stats.chi2.sf(chi2_ref, dof_ref))
    return out
