"""Publication-grade plots for multi-planet JWST science results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from ..inference import DecontaminationResult
from .style import (
    C_BERM,
    C_CERU,
    C_COBA,
    C_GRAY,
    C_GRAY_ERR,
    C_GRID,
    C_INK,
    C_OCRE,
    apply_gennie_style,
    export_figure_dual,
    format_plain_yaxis,
)


def _format_log_wavelength(
    ax: plt.Axes, xlim: tuple[float, float] = (0.60, 5.30)
) -> None:
    """Apply clean logarithmic wavelength ticks in micrometers."""
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ticks = [
        t
        for t in (0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
        if xlim[0] <= t <= xlim[1]
    ]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_trappist1d_decontamination(
    result: DecontaminationResult,
    *,
    visit_dates: list[str] | None = None,
    save_dir: Path | str | None = None,
    stem: str = "trappist1d_decontamination",
    show: bool = True,
) -> plt.Figure:
    """Plot raw vs. decontaminated TRAPPIST-1d visits and the combined spectrum.

    Parameters
    ----------
    result : DecontaminationResult
        Joint two-visit decontamination result for TRAPPIST-1d.
    visit_dates : list[str] | None
        Optional UTC date strings for Visits 1 and 2.
    save_dir : Path | str | None
        Optional output directory for dual PNG/PDF export.
    stem : str
        Filename stem used when ``save_dir`` is provided.
    show : bool
        Keep figure open for inline notebook display when ``True``.

    Returns
    -------
    plt.Figure
        Two-panel figure comparing per-visit raw/corrected depths (left) and
        the combined 2-visit decontaminated spectrum (right).
    """
    apply_gennie_style()
    wl = result.wl_um
    dates = visit_dates or ["Visit 1", "Visit 2"]
    visit_colors = (C_CERU, C_OCRE)

    fig, (ax_vis, ax_comb) = plt.subplots(
        1, 2, figsize=(11.8, 4.3), sharex=True, constrained_layout=True
    )

    ax_vis.axhline(
        result.d_ref_ppm,
        color=C_GRAY,
        linestyle="--",
        linewidth=1.0,
        label=rf"Agol+21 $D_{{\rm ref}}$ ({result.d_ref_ppm:.0f} ppm)",
        zorder=1,
    )
    for v_idx in range(result.y_obs_ppm.shape[0]):
        col = visit_colors[v_idx % len(visit_colors)]
        tag = (
            f"V{v_idx + 1} ({dates[v_idx]})"
            if v_idx < len(dates)
            else f"V{v_idx + 1}"
        )
        ax_vis.errorbar(
            wl,
            result.y_obs_ppm[v_idx],
            yerr=result.y_err_ppm[v_idx],
            fmt="^",
            markersize=3.2,
            elinewidth=0.7,
            color=col,
            alpha=0.38,
            label=f"{tag} raw",
            zorder=2,
        )
        ax_vis.errorbar(
            wl,
            result.c_ppm[v_idx],
            yerr=result.sigma_c_tot_ppm[v_idx],
            fmt="o",
            markersize=3.6,
            elinewidth=1.0,
            color=col,
            label=(
                rf"{tag} $C$ ($\hat{{b}}_{v_idx + 1}$="
                f"{result.b_hat_ppm[v_idx]:+.0f} ppm)"
            ),
            zorder=3,
        )

    _format_log_wavelength(ax_vis)
    ax_vis.set_xlabel(r"Wavelength [$\mu$m]")
    ax_vis.set_ylabel("Transit depth [ppm]")
    ax_vis.set_title("TRAPPIST-1d: Individual Visits", loc="left", color=C_INK)
    ax_vis.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_vis)
    ax_vis.legend(
        loc="best",
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    ax_comb.axhspan(
        result.d_ref_ppm - result.sigma_d_ref_ppm,
        result.d_ref_ppm + result.sigma_d_ref_ppm,
        color=C_GRID,
        alpha=0.55,
        zorder=1,
        label=(
            rf"Agol+21 $D_{{\rm ref}}$ "
            rf"({result.d_ref_ppm:.0f} $\pm$ {result.sigma_d_ref_ppm:.0f} ppm)"
        ),
    )
    ax_comb.axhline(
        result.d_ref_ppm, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=2
    )

    comb_st = result.flat_combined_tot
    ax_comb.errorbar(
        wl,
        result.c_combined_ppm,
        yerr=result.sigma_c_combined_tot_ppm,
        fmt="o",
        markersize=4.4,
        elinewidth=1.2,
        capsize=2.0,
        color=C_COBA,
        label=(
            rf"GENNIE 2-visit $C$ ($\chi^2_\nu$ = {comb_st['chi2_nu']:.2f}, "
            rf"$p$ = {comb_st['p_value']:.2f})"
        ),
        zorder=3,
    )
    _format_log_wavelength(ax_comb)
    ax_comb.set_xlabel(r"Wavelength [$\mu$m]")
    ax_comb.set_title(
        "TRAPPIST-1d: Combined Spectrum", loc="left", color=C_INK
    )
    ax_comb.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_comb)
    ax_comb.legend(
        loc="best",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig


def plot_trappist1bc_back_to_back(
    res_b: DecontaminationResult,
    res_c: DecontaminationResult,
    *,
    eps_rmse_pct: float | None = None,
    save_dir: Path | str | None = None,
    stem: str = "trappist1bc_back_to_back",
    show: bool = True,
) -> plt.Figure:
    """Compare back-to-back TRAPPIST-1b and 1c stellar factors and spectra.

    Because the two transits occurred consecutively on 2024 July 9, independent
    single-visit inferences should recover nearly identical chromatic stellar
    contamination factors ``epsilon_eff(lambda)``.
    """
    apply_gennie_style()
    fig, (ax_eps, ax_spec) = plt.subplots(
        1, 2, figsize=(12.0, 4.4), constrained_layout=True
    )

    wl_b = res_b.wl_um
    wl_c = res_c.wl_um
    ax_eps.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=1)
    for res, label, col, ls in (
        (res_b, "TRAPPIST-1b", C_BERM, "-"),
        (res_c, "TRAPPIST-1c", C_CERU, "--"),
    ):
        eps = res.eps_eff[0]
        sig = res.sigma_eps_eff_tot[0]
        ax_eps.fill_between(
            res.wl_um, eps - sig, eps + sig, color=col, alpha=0.18, linewidth=0
        )
        ax_eps.plot(
            res.wl_um,
            eps,
            color=col,
            linestyle=ls,
            linewidth=2.0,
            label=label,
            zorder=3,
        )

    title_eps = (
        r"Back-to-Back Stellar Factors $\hat{\varepsilon}_{\rm eff}(\lambda)$"
    )
    if eps_rmse_pct is not None:
        title_eps += rf" (RMSE = {eps_rmse_pct:.2f}%)"
    _format_log_wavelength(ax_eps, xlim=(float(min(wl_b[0], wl_c[0])), 5.30))
    ax_eps.set_xlabel(r"Wavelength [$\mu$m]")
    ax_eps.set_ylabel(
        r"Effective stellar factor $\hat{\varepsilon}_{\rm eff}$"
    )
    ax_eps.set_title(title_eps, loc="left", color=C_INK)
    ax_eps.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_eps)
    ax_eps.legend(
        loc="best",
        fontsize=8.4,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    # Display native-bin corrected depths alongside subtle binned guides for legibility.
    for res, label, col in (
        (res_b, "TRAPPIST-1b", C_BERM),
        (res_c, "TRAPPIST-1c", C_CERU),
    ):
        st = res.flat_visits_tot[0]
        ax_spec.axhline(
            res.d_ref_ppm, color=col, linestyle=":", linewidth=1.1, alpha=0.8
        )
        ax_spec.errorbar(
            res.wl_um,
            res.c_ppm[0],
            yerr=res.sigma_c_tot_ppm[0],
            fmt="o",
            markersize=2.1,
            elinewidth=0.45,
            color=col,
            alpha=0.45,
            label=(
                rf"{label} $C$ (mean={st['mean_ppm']:.0f} ppm, "
                rf"$\chi^2_\nu$={st['chi2_nu']:.2f})"
            ),
            zorder=2,
        )

    _format_log_wavelength(ax_spec, xlim=(float(min(wl_b[0], wl_c[0])), 5.30))
    ax_spec.set_xlabel(r"Wavelength [$\mu$m]")
    ax_spec.set_ylabel("Decontaminated depth [ppm]")
    ax_spec.set_title(
        "Native-Bin Corrected Spectra (dotted = Agol+21)",
        loc="left",
        color=C_INK,
    )
    ax_spec.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_spec)
    ax_spec.legend(
        loc="best",
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig


def plot_jwst_system_overview(
    records: list[dict[str, Any]],
    *,
    save_dir: Path | str | None = None,
    stem: str = "jwst_trappist1_system_overview",
    show: bool = True,
) -> plt.Figure:
    """Summarize raw vs. corrected mean depth offsets and flat-line chi2_nu.

    Parameters
    ----------
    records : list[dict[str, Any]]
        One dictionary per planet with keys ``label``, ``d_ref_ppm``,
        ``sigma_d_ref_ppm``, ``raw_mean_ppm``, ``corr_mean_ppm``,
        ``raw_chi2_nu``, and ``corr_chi2_nu``.
    """
    apply_gennie_style()
    labels = [r["label"].replace(" (", "\n(") for r in records]
    x = np.arange(len(records), dtype=np.float64)
    width = 0.34

    fig, (ax_depth, ax_chi) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), constrained_layout=True
    )

    raw_delta = np.array([r["raw_mean_ppm"] - r["d_ref_ppm"] for r in records])
    corr_delta = np.array(
        [r["corr_mean_ppm"] - r["d_ref_ppm"] for r in records]
    )
    sig_ref = np.array([r["sigma_d_ref_ppm"] for r in records])

    ax_depth.axhline(
        0.0, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=1
    )
    for i in range(len(records)):
        ax_depth.fill_between(
            [i - 0.45, i + 0.45],
            -sig_ref[i],
            sig_ref[i],
            color=C_GRID,
            alpha=0.65,
            zorder=0,
            label=r"Agol+21 $\pm 1\sigma_{D_{\rm ref}}$" if i == 0 else None,
        )
    ax_depth.bar(
        x - width / 2,
        raw_delta,
        width,
        color=C_GRAY_ERR,
        alpha=0.8,
        label="Raw",
    )
    ax_depth.bar(
        x + width / 2,
        corr_delta,
        width,
        color=C_COBA,
        alpha=0.9,
        label="GENNIE $C$",
    )
    ax_depth.set_xticks(x)
    ax_depth.set_xticklabels(labels)
    ax_depth.set_ylabel(r"Weighted mean $-$ $D_{\rm ref}$ [ppm]")
    ax_depth.set_title(
        "Recovery of Catalog Transit Depths", loc="left", color=C_INK
    )
    ax_depth.grid(True, axis="y", color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_depth)
    ax_depth.legend(
        loc="best",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    raw_c2 = np.array([r["raw_chi2_nu"] for r in records])
    corr_c2 = np.array([r["corr_chi2_nu"] for r in records])
    ax_chi.axhline(
        1.0,
        color=C_GRAY,
        linestyle="--",
        linewidth=1.0,
        label="Ideal flat = 1.0",
    )
    ax_chi.bar(
        x - width / 2, raw_c2, width, color=C_BERM, alpha=0.72, label="Raw"
    )
    ax_chi.bar(
        x + width / 2,
        corr_c2,
        width,
        color=C_CERU,
        alpha=0.92,
        label="GENNIE $C$",
    )
    ax_chi.set_xticks(x)
    ax_chi.set_xticklabels(labels)
    ax_chi.set_ylabel(r"Flat-baseline $\chi^2_\nu$")
    ax_chi.set_title(
        "Flat-Baseline Consistency Before vs. After", loc="left", color=C_INK
    )
    ax_chi.grid(True, axis="y", color=C_GRID, linewidth=0.5, alpha=0.75)
    ax_chi.legend(
        loc="best",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig
