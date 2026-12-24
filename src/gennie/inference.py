"""High-level inference API for decontaminating exoplanet transmission spectra."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .architecture import (
    GENNIENet,
    load_gennie_model,
    predict_with_uncertainty,
    prepare_tokens,
)
from .catalog import WL_BOUNDS_UM_DEFAULT
from .operators import (
    build_log_grid,
    build_rebin_matrix,
    edges_from_centers,
    flat_spectrum_stats,
    inverse_variance_combine,
)
from .paths import DEFAULT_PATHS


@dataclass
class DecontaminationResult:
    """Structured output returned by :func:`decontaminate_campaign`.

    Use ``c_ppm`` for each corrected visit and ``c_combined_ppm`` together
    with ``sigma_c_combined_tot_ppm`` for the combined corrected spectrum.
    The ``export_poseidon_dat`` method writes that combined spectrum to disk.
    The auxiliary reconstruction ``p_hat_500_ppm`` helps project the
    stellar factor to the observed bins and is available for diagnostics.

    Depths, offsets and their uncertainties are in ppm. Stellar factors and
    their uncertainties are dimensionless. All uncertainties are marginal.

    J is the number of visits and N the number of observed bins. Wavelengths
    are in micrometers. Per-visit spectra have shape (J, N); combined spectra
    have shape (N,).

    Attributes
    ----------
    wl_um, edges_um, wl_500_um : np.ndarray
        Observed centers and edges and internal 500-bin centers. Edges have
        shape (N + 1,) for contiguous bins or (N, 2) for individual bounds.
    y_obs_ppm, y_err_ppm : np.ndarray
        Observed depths and instrumental 1-sigma errors, shape (J, N).
    d_ref_ppm, sigma_d_ref_ppm : float
        Reference transit depth and its catalog uncertainty, in ppm.
    c_ppm : np.ndarray
        Corrected depth per visit on the observed bins, shape (J, N).
    sigma_c_inst_ppm, sigma_c_tot_ppm : np.ndarray
        Instrumental and total marginal errors for each corrected visit.
    c_combined_ppm : np.ndarray
        Corrected visits combined using total-error inverse-variance weights.
    sigma_c_combined_inst_ppm, sigma_c_combined_tot_ppm : np.ndarray
        Combined errors calculated with instrumental and total weights,
        respectively. The combined central spectrum uses total weights.
    eps_eff : np.ndarray
        Effective stellar factor per visit and observed bin, shape (J, N).
    sigma_eps_eff_epi, sigma_eps_eff_ale, sigma_eps_eff_tot : np.ndarray
        Epistemic, aleatoric and total marginal errors on the effective factor.
    eps_500, sigma_eps_500_tot : np.ndarray
        Stellar factors and total errors on the internal grid, shape (J, 500).
    b_hat_ppm, sigma_b_ppm : np.ndarray
        Additive offset and total error per visit, shape (J,).
    p_hat_500_ppm, sigma_p_500_ppm : np.ndarray
        Auxiliary planetary reconstruction and its marginal error, (500,).
    flat_visits_raw, flat_visits_tot : list[dict[str, float]]
        Flat-spectrum statistics for raw and corrected individual visits.
    flat_combined_raw, flat_combined_tot : dict[str, float]
        Corresponding statistics for combined raw and corrected spectra.
    """

    wl_um: np.ndarray
    edges_um: np.ndarray
    wl_500_um: np.ndarray
    y_obs_ppm: np.ndarray
    y_err_ppm: np.ndarray
    d_ref_ppm: float
    sigma_d_ref_ppm: float
    c_ppm: np.ndarray
    sigma_c_inst_ppm: np.ndarray
    sigma_c_tot_ppm: np.ndarray
    c_combined_ppm: np.ndarray
    sigma_c_combined_inst_ppm: np.ndarray
    sigma_c_combined_tot_ppm: np.ndarray
    eps_eff: np.ndarray
    sigma_eps_eff_epi: np.ndarray
    sigma_eps_eff_ale: np.ndarray
    sigma_eps_eff_tot: np.ndarray
    eps_500: np.ndarray
    sigma_eps_500_tot: np.ndarray
    b_hat_ppm: np.ndarray
    sigma_b_ppm: np.ndarray
    p_hat_500_ppm: np.ndarray
    sigma_p_500_ppm: np.ndarray
    flat_visits_raw: list[dict[str, float]]
    flat_visits_tot: list[dict[str, float]]
    flat_combined_raw: dict[str, float]
    flat_combined_tot: dict[str, float]

    def format_summary(self) -> str:
        """Return a concise, human-readable summary table of per-visit statistics."""
        lines = [
            f"GENNIE decontamination summary ({self.y_obs_ppm.shape[0]} "
            f"visit(s) x {self.y_obs_ppm.shape[1]} bins | "
            f"D_ref = {self.d_ref_ppm:.1f} +/- "
            f"{self.sigma_d_ref_ppm:.1f} ppm)",
            "Visit | Raw mean [ppm] | Raw chi2_nu | b_hat [ppm] | Corr mean [ppm] "
            "| Corr chi2_nu (p)",
            "-" * 88,
        ]
        for v_idx in range(self.y_obs_ppm.shape[0]):
            r_st = self.flat_visits_raw[v_idx]
            c_st = self.flat_visits_tot[v_idx]
            lines.append(
                f"  V{v_idx + 1:<2d} | {r_st['mean_ppm']:14.1f} | "
                f"{r_st['chi2_nu']:11.2f} | "
                f"{self.b_hat_ppm[v_idx]:+11.1f} | {c_st['mean_ppm']:15.1f} | "
                f"{c_st['chi2_nu']:6.2f} ({c_st['p_value']:.3f})"
            )
        lines.append("-" * 88)
        cr = self.flat_combined_raw
        ct = self.flat_combined_tot
        lines.append(
            f" Comb | {cr['mean_ppm']:14.1f} | "
            f"{cr['chi2_nu']:11.2f} | {'--':>11s} | "
            f"{ct['mean_ppm']:15.1f} | "
            f"{ct['chi2_nu']:6.2f} ({ct['p_value']:.3f})"
        )
        return "\n".join(lines)

    def export_poseidon_dat(
        self,
        output_path: Path | str,
        *,
        use_total_error: bool = True,
    ) -> Path:
        """Export the combined native-bin spectrum in POSEIDON ``.dat`` format.

        Columns written (whitespace-separated):
        ``wavelength_um  half_width_um  transit_depth_fraction  error_fraction``.

        output_path is the destination; parent directories are created as
        needed. With use_total_error=True, export the total marginal error;
        otherwise export the instrumental-only combined error. Return the
        path to the written file.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        edges = np.asarray(self.edges_um, dtype=np.float64)
        half_w = (
            0.5 * (edges[:, 1] - edges[:, 0])
            if edges.ndim == 2
            else 0.5 * np.diff(edges)
        )
        err_ppm = (
            self.sigma_c_combined_tot_ppm
            if use_total_error
            else self.sigma_c_combined_inst_ppm
        )
        table = np.column_stack(
            [
                self.wl_um,
                half_w,
                self.c_combined_ppm * 1e-6,
                err_ppm * 1e-6,
            ]
        )
        err_kind = (
            "total propagated" if use_total_error else "instrumental scaled"
        )
        header = (
            f"GENNIE combined spectrum ({self.y_obs_ppm.shape[0]} visits, "
            f"{err_kind} 1-sigma)\n"
            f"Columns: wavelength_um  half_width_um  transit_depth  error"
        )
        np.savetxt(out, table, fmt="%.8e", header=header, comments="# ")
        return out


def load_gennie(
    checkpoint_path: Path | str | None = None,
    device: torch.device | str | None = None,
) -> tuple[GENNIENet, dict[str, Any], dict[str, Any]]:
    """Load the frozen GENNIE model checkpoint, stats, and metadata.

    Parameters
    ----------
    checkpoint_path : Path | str | None
        Path to ``gennie_trappist1_prism_v1.pt``. Defaults to
        ``DEFAULT_PATHS.model_path`` (overridable via ``GENNIE_MODEL_PATH``).
    device : torch.device | str | None
        Target compute device. Uses CUDA when available, otherwise CPU.

    Returns
    -------
    tuple[GENNIENet, dict[str, Any], dict[str, Any]]
        ``(model, stats, checkpoint_metadata)`` with the model in ``.eval()`` mode.
    """
    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else DEFAULT_PATHS.model_path
    )
    model, stats, ck = load_gennie_model(path, device=device)
    meta = {
        "checkpoint_path": str(path),
        "best_epoch": ck.get("best_epoch"),
        "best_loss": ck.get("best_loss"),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "u_sig_mode": stats.get("u_sig_mode", "log"),
        "resolutions_train": stats.get("resolutions_train"),
        "device": str(next(model.parameters()).device),
    }
    return model, stats, meta


def _resolve_edges_um(
    wl_um: np.ndarray,
    *,
    edges_um: np.ndarray | None = None,
    dlam_um: np.ndarray | None = None,
    bin_bounds_um: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve bin edges from explicit edges, widths, bounds, or bin centers."""
    n_bins = int(wl_um.size)
    if bin_bounds_um is not None:
        arr = np.asarray(bin_bounds_um, dtype=np.float64)
        if arr.shape != (n_bins, 2) or np.any(arr[:, 1] <= arr[:, 0]):
            raise ValueError(
                "bin_bounds_um must have shape (N, 2) with hi > lo."
            )
        return arr
    if edges_um is not None:
        arr = np.asarray(edges_um, dtype=np.float64)
        if arr.ndim == 1 and arr.size == n_bins + 1:
            if np.any(np.diff(arr) <= 0.0):
                raise ValueError("edges_um must be strictly increasing.")
            return arr
        if arr.shape == (n_bins, 2):
            if np.any(arr[:, 1] <= arr[:, 0]):
                raise ValueError("2D edges_um must satisfy hi > lo.")
            return arr
        raise ValueError("edges_um must have shape (N + 1,) or (N, 2).")
    if dlam_um is not None:
        w = np.asarray(dlam_um, dtype=np.float64)
        if w.shape != (n_bins,) or np.any(w <= 0.0):
            raise ValueError(
                "dlam_um must have shape (N,) with positive widths."
            )
        return np.column_stack([wl_um - 0.5 * w, wl_um + 0.5 * w])
    return edges_from_centers(wl_um)


def decontaminate_campaign(
    model: GENNIENet,
    stats: dict[str, Any],
    *,
    wl_um: np.ndarray,
    y_ppm: np.ndarray,
    yerr_ppm: np.ndarray,
    d_ref_ppm: float,
    sigma_d_ref_ppm: float = 0.0,
    edges_um: np.ndarray | None = None,
    dlam_um: np.ndarray | None = None,
    bin_bounds_um: np.ndarray | None = None,
    n_mc_epistemic: int = 40,
    n_mc_aleatoric: int = 30,
    propagate_dref_uncertainty: bool = True,
    seed: int = 20261124,
) -> DecontaminationResult:
    """Decontaminate a single-visit or multi-visit transmission spectrum campaign.

    Parameters
    ----------
    model : GENNIENet
        Frozen model returned by :func:`load_gennie`.
    stats : dict[str, Any]
        Frozen normalization dictionary returned by :func:`load_gennie`.
    wl_um : np.ndarray
        Bin center wavelengths ``(N,)`` in micrometers (within ``[0.6, 5.3]`` um).
    y_ppm : np.ndarray
        Observed transit depths in ppm with shape ``(N,)`` (single visit) or
        ``(J, N)`` (multi-visit). Negative noisy depths are preserved untouched.
    yerr_ppm : np.ndarray
        1-sigma instrumental transit-depth uncertainties in ppm matching ``y_ppm``.
    d_ref_ppm : float
        Catalog geometric reference depth ``(R_p / R_*)^2`` in ppm (positive).
    sigma_d_ref_ppm : float
        1-sigma catalog uncertainty on ``d_ref_ppm`` in ppm (default ``0.0``).
    edges_um : np.ndarray | None
        Optional contiguous edges ``(N + 1,)`` or explicit bounds ``(N, 2)`` in um.
    dlam_um : np.ndarray | None
        Optional full bin widths ``(N,)`` in um (used only if ``edges_um`` is omitted).
    bin_bounds_um : np.ndarray | None
        Optional explicit per-bin ``[lo, hi]`` intervals ``(N, 2)`` in um.
    n_mc_epistemic : int
        Number of MC Dropout forward passes (default ``40``).
    n_mc_aleatoric : int
        Number of joint flux and catalog-depth perturbations (default ``30``).
    propagate_dref_uncertainty : bool
        Perturb ``d_ref_ppm`` jointly during aleatoric MC passes (default ``True``).
    seed : int
        Deterministic random seed for uncertainty propagation.

    Returns
    -------
    DecontaminationResult
        Per-visit and combined decontaminated spectra, effective chromatic factors,
        additive offsets, auxiliary planetary reconstruction, and flat-baseline stats.
    """
    wl: np.ndarray = np.asarray(wl_um, dtype=np.float64)
    if wl.ndim != 1 or wl.size < 2 or np.any(np.diff(wl) <= 0.0):
        raise ValueError(
            "wl_um must be 1D with at least 2 strictly increasing values."
        )

    y_arr: np.ndarray = np.asarray(y_ppm, dtype=np.float64)
    e_arr: np.ndarray = np.asarray(yerr_ppm, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr[None, :]
    if e_arr.ndim == 1:
        e_arr = e_arr[None, :]
    if y_arr.shape != e_arr.shape or y_arr.shape[1] != wl.size:
        raise ValueError(
            "y_ppm and yerr_ppm must have matching shape (N,) or (J, N)."
        )
    if (
        not np.isfinite(y_arr).all()
        or not np.isfinite(e_arr).all()
        or np.any(e_arr < 0.0)
    ):
        raise ValueError(
            "y_ppm and yerr_ppm must be finite with non-negative uncertainties."
        )
    if float(d_ref_ppm) <= 0.0 or float(sigma_d_ref_ppm) < 0.0:
        raise ValueError(
            "d_ref_ppm must be positive and sigma_d_ref_ppm must be non-negative."
        )

    # Map the model's internal wavelength grid onto the observed bin edges.
    edges = _resolve_edges_um(
        wl, edges_um=edges_um, dlam_um=dlam_um, bin_bounds_um=bin_bounds_um
    )
    wl_500, edges_500 = build_log_grid(500, WL_BOUNDS_UM_DEFAULT)
    rebin_np = build_rebin_matrix(edges_500, edges)

    dev = next(model.parameters()).device
    # The network works in transit-depth fractions, while the API uses ppm.
    y_frac = y_arr * 1e-6
    e_frac = e_arr * 1e-6
    d_ref_frac = float(d_ref_ppm) * 1e-6
    sigma_d_ref_frac = float(sigma_d_ref_ppm) * 1e-6

    tokens, l_ref, u_ref = prepare_tokens(
        wl,
        edges,
        y_frac[None, :, :],
        e_frac[None, :, :],
        stats,
        d_ref=d_ref_frac,
        sigma_d_ref=sigma_d_ref_frac,
    )
    unc = predict_with_uncertainty(
        model,
        torch.as_tensor(tokens, dtype=torch.float32, device=dev),
        torch.as_tensor(l_ref, dtype=torch.float32, device=dev),
        torch.as_tensor(y_frac[None, :, :], dtype=torch.float32, device=dev),
        torch.as_tensor(e_frac[None, :, :], dtype=torch.float32, device=dev),
        stats,
        u_ref=torch.as_tensor(u_ref, dtype=torch.float32, device=dev),
        d_ref=d_ref_frac,
        sigma_d_ref=sigma_d_ref_frac,
        rebin_matrix=torch.as_tensor(
            rebin_np, dtype=torch.float32, device=dev
        ),
        n_mc_epistemic=int(n_mc_epistemic),
        n_mc_aleatoric=int(n_mc_aleatoric),
        propagate_dref_uncertainty=bool(propagate_dref_uncertainty),
        seed=int(seed),
    )

    # Remove the single campaign batch dimension and return depths in ppm.
    c_ppm: np.ndarray = unc["c_nativo"][0].detach().cpu().numpy() * 1e6
    sig_ci_ppm: np.ndarray = (
        unc["sigma_c_inst"][0].detach().cpu().numpy() * 1e6
    )
    sig_ct_ppm: np.ndarray = unc["sigma_c_tot"][0].detach().cpu().numpy() * 1e6
    eps_eff: np.ndarray = unc["eps_eff_n"][0].detach().cpu().numpy()
    sig_eff_epi = unc["sigma_eps_epi_n"][0].detach().cpu().numpy()
    sig_eff_ale = unc["sigma_eps_ale_n"][0].detach().cpu().numpy()
    sig_eff_tot = unc["sigma_eps_tot_n"][0].detach().cpu().numpy()
    eps_500 = unc["eps_hat_500"][0].detach().cpu().numpy()
    sig_eps_500_tot = unc["sigma_eps_tot_500"][0].detach().cpu().numpy()
    b_hat_ppm: np.ndarray = unc["b_hat"][0].detach().cpu().numpy() * 1e6
    sig_b_ppm = unc["sigma_b_tot"][0].detach().cpu().numpy() * 1e6
    p_hat_500_ppm = unc["p_hat_500"][0].detach().cpu().numpy() * 1e6
    sig_p_500_ppm = unc["sigma_p_tot_500"][0].detach().cpu().numpy() * 1e6

    y_raw_comb, e_raw_comb = inverse_variance_combine(y_arr, e_arr)
    c_comb_inst, e_comb_inst = inverse_variance_combine(c_ppm, sig_ci_ppm)
    c_comb_tot, e_comb_tot = inverse_variance_combine(c_ppm, sig_ct_ppm)
    # Keep the central spectrum consistent with total-error IVW weighting.
    _ = c_comb_inst

    j_visits = int(y_arr.shape[0])
    flat_visits_raw = [
        flat_spectrum_stats(y_arr[v], e_arr[v], d_ref_ppm=float(d_ref_ppm))
        for v in range(j_visits)
    ]
    flat_visits_tot = [
        flat_spectrum_stats(
            c_ppm[v], sig_ct_ppm[v], d_ref_ppm=float(d_ref_ppm)
        )
        for v in range(j_visits)
    ]
    flat_comb_raw = flat_spectrum_stats(
        y_raw_comb, e_raw_comb, d_ref_ppm=float(d_ref_ppm)
    )
    flat_comb_tot = flat_spectrum_stats(
        c_comb_tot, e_comb_tot, d_ref_ppm=float(d_ref_ppm)
    )

    return DecontaminationResult(
        wl_um=wl,
        edges_um=edges,
        wl_500_um=wl_500,
        y_obs_ppm=y_arr,
        y_err_ppm=e_arr,
        d_ref_ppm=float(d_ref_ppm),
        sigma_d_ref_ppm=float(sigma_d_ref_ppm),
        c_ppm=c_ppm,
        sigma_c_inst_ppm=sig_ci_ppm,
        sigma_c_tot_ppm=sig_ct_ppm,
        c_combined_ppm=c_comb_tot,
        sigma_c_combined_inst_ppm=e_comb_inst,
        sigma_c_combined_tot_ppm=e_comb_tot,
        eps_eff=eps_eff,
        sigma_eps_eff_epi=sig_eff_epi,
        sigma_eps_eff_ale=sig_eff_ale,
        sigma_eps_eff_tot=sig_eff_tot,
        eps_500=eps_500,
        sigma_eps_500_tot=sig_eps_500_tot,
        b_hat_ppm=b_hat_ppm,
        sigma_b_ppm=sig_b_ppm,
        p_hat_500_ppm=p_hat_500_ppm,
        sigma_p_500_ppm=sig_p_500_ppm,
        flat_visits_raw=flat_visits_raw,
        flat_visits_tot=flat_visits_tot,
        flat_combined_raw=flat_comb_raw,
        flat_combined_tot=flat_comb_tot,
    )
