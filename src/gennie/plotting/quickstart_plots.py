"""Clean, publication-grade plots for the TRAPPIST-1e quickstart notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from ..inference import DecontaminationResult
from ..operators import flat_spectrum_stats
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

_VISIT_COLORS = (C_CERU, C_OCRE, C_BERM, C_COBA)
_VISIT_LINESTYLES = ("-", "--", "-.", ":")
_VISIT_LABELS = (
    "Visit 1 (2023-06-22)",
    "Visit 2 (2023-06-28)",
    "Visit 3 (2023-07-23)",
    "Visit 4 (2023-10-28)",
)


def plot_trappist1e_raw_visits(
    wl_um: np.ndarray,
    y_ppm: np.ndarray,
    yerr_ppm: np.ndarray,
    d_ref_ppm: float,
    sigma_d_ref_ppm: float,
    *,
    visits: list[dict[str, Any]] | None = None,
    save_dir: Path | str | None = None,
    stem: str = "trappist1e_raw_jwst_visits",
    show: bool = True,
) -> plt.Figure:
    """Plot the raw JWST/NIRSpec PRISM visits before decontamination.

    Parameters
    ----------
    wl_um : np.ndarray
        Native wavelength bin centers ``(N,)`` in micrometers.
    y_ppm : np.ndarray
        Raw observed transit depths ``(J, N)`` in ppm.
    yerr_ppm : np.ndarray
        1-sigma instrumental uncertainties ``(J, N)`` in ppm.
    d_ref_ppm : float
        Catalog white-light reference depth in ppm.
    sigma_d_ref_ppm : float
        1-sigma catalog uncertainty on ``d_ref_ppm`` in ppm.
    visits : list[dict[str, Any]] | None
        Optional visit metadata list (each with ``visit_id`` and ``date``).
    save_dir : Path | str | None
        Directory where dual PNG/PDF files are written when provided.
    stem : str
        Filename stem used for dual export.
    show : bool
        Keep figure open for notebook display when ``True``.

    Returns
    -------
    plt.Figure
        2x2 multi-visit raw spectrum figure.
    """
    apply_gennie_style()
    wl = np.asarray(wl_um, dtype=np.float64)
    y_arr = np.asarray(y_ppm, dtype=np.float64)
    e_arr = np.asarray(yerr_ppm, dtype=np.float64)
    n_vis = y_arr.shape[0]
    n_cols = 2
    n_rows = int(np.ceil(n_vis / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(11.5, 3.1 * n_rows),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for v in range(n_vis):
        ax = axes_flat[v]
        color = _VISIT_COLORS[v % len(_VISIT_COLORS)]
        if visits is not None and v < len(visits):
            label = f"Visit {visits[v]['visit_id']} ({visits[v]['date']})"
        elif v < len(_VISIT_LABELS):
            label = _VISIT_LABELS[v]
        else:
            label = f"Visit {v + 1}"

        st = flat_spectrum_stats(
            y_arr[v], e_arr[v], d_ref_ppm=float(d_ref_ppm)
        )
        ax.axhspan(
            d_ref_ppm - sigma_d_ref_ppm,
            d_ref_ppm + sigma_d_ref_ppm,
            color=C_GRID,
            alpha=0.55,
            zorder=1,
            label=(
                rf"Agol+21 $D_{{\rm ref}}$ ({d_ref_ppm:.0f} $\pm$ "
                rf"{sigma_d_ref_ppm:.0f} ppm)"
                if v == 0
                else None
            ),
        )
        ax.axhline(
            d_ref_ppm, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=2
        )
        ax.errorbar(
            wl,
            y_arr[v],
            yerr=e_arr[v],
            fmt="o",
            markersize=3.0,
            elinewidth=0.85,
            color=color,
            alpha=0.88,
            label=(
                rf"Raw visit (mean = {st['mean_ppm']:.0f} ppm, "
                rf"$\chi^2_\nu$ = {st['chi2_nu']:.2f})"
            ),
            zorder=3,
        )
        ax.set_xscale("log")
        ax.set_title(label, loc="left", color=C_INK)
        ax.grid(True, color=C_GRID, linewidth=0.5, alpha=0.7)
        format_plain_yaxis(ax)
        ax.legend(
            loc="upper right",
            fontsize=7.8,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
        )

    for v in range(n_vis, axes_flat.size):
        axes_flat[v].set_visible(False)

    for ax in axes_flat[0::n_cols]:
        ax.set_ylabel("Raw transit depth [ppm]")
    for ax in axes_flat[-n_cols:]:
        ax.set_xlabel(r"Wavelength [$\mu$m]")
        ax.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
        ax.set_xticklabels(["0.7", "1.0", "1.5", "2.0", "3.0", "4.0", "5.0"])
        ax.xaxis.set_minor_formatter(NullFormatter())

    axes_flat[0].set_xlim(0.60, 5.30)
    axes_flat[0].set_ylim(2800.0, 7600.0)
    fig.suptitle(
        "Raw JWST/NIRSpec PRISM Visits of TRAPPIST-1e (Espinoza et al. 2025)",
        color=C_INK,
    )

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig


def plot_trappist1e_gennie_outputs(
    result: DecontaminationResult,
    *,
    save_dir: Path | str | None = None,
    stem: str = "trappist1e_gennie_inferred_outputs",
    show: bool = True,
) -> plt.Figure:
    """Plot GENNIE's stellar factors, visit offsets and auxiliary spectrum.

    Parameters
    ----------
    result : DecontaminationResult
        Output object returned by :func:`gennie.decontaminate_campaign`.
    save_dir : Path | str | None
        Directory where dual PNG/PDF files are written when provided.
    stem : str
        Filename stem used for dual export.
    show : bool
        Keep figure open for notebook display when ``True``.

    Returns
    -------
    plt.Figure
        Figure with effective stellar factors, visit offsets and the auxiliary spectrum.
    """
    apply_gennie_style()
    wl = result.wl_um
    n_vis = result.y_obs_ppm.shape[0]
    fig = plt.figure(figsize=(11.5, 7.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[2.25, 1.0])
    ax_eps = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_p = fig.add_subplot(grid[1, :])

    ax_eps.axhline(
        1.0,
        color=C_GRAY,
        linestyle="--",
        linewidth=1.0,
        label=r"Uncontaminated star ($\varepsilon_{\rm eff} = 1$)",
        zorder=1,
    )
    for v in range(n_vis):
        color = _VISIT_COLORS[v % len(_VISIT_COLORS)]
        ls = _VISIT_LINESTYLES[v % len(_VISIT_LINESTYLES)]
        label = (
            _VISIT_LABELS[v] if v < len(_VISIT_LABELS) else f"Visit {v + 1}"
        )
        eps_v = result.eps_eff[v]
        sig_v = result.sigma_eps_eff_tot[v]
        ax_eps.fill_between(
            wl,
            eps_v - sig_v,
            eps_v + sig_v,
            color=color,
            alpha=0.16,
            linewidth=0.0,
            zorder=2,
        )
        ax_eps.plot(
            wl,
            eps_v,
            color=color,
            linestyle=ls,
            linewidth=1.9,
            label=rf"{label} ($\pm 1\sigma_{{\rm tot}}$)",
            zorder=3,
        )

    ax_eps.set_xscale("log")
    ax_eps.set_xlim(0.60, 5.30)
    ax_eps.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    ax_eps.set_xticklabels(["0.7", "1.0", "1.5", "2.0", "3.0", "4.0", "5.0"])
    ax_eps.xaxis.set_minor_formatter(NullFormatter())
    ax_eps.set_xlabel(r"Wavelength [$\mu$m]")
    ax_eps.set_ylabel(
        r"Effective stellar contamination factor $\hat{\varepsilon}_{\rm eff}$"
    )
    ax_eps.set_title(
        r"Inferred Chromatic Stellar Factors $\hat{\varepsilon}_{\rm eff}(\lambda)$",
        loc="left",
    )
    ax_eps.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax_eps)
    ax_eps.legend(
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    y_pos = np.arange(n_vis, dtype=np.float64)
    ax_b.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=1)
    for v in range(n_vis):
        color = _VISIT_COLORS[v % len(_VISIT_COLORS)]
        b_val = float(result.b_hat_ppm[v])
        b_sig = float(result.sigma_b_ppm[v])
        ax_b.errorbar(
            b_val,
            y_pos[v],
            xerr=b_sig,
            fmt="o",
            markersize=6.0,
            elinewidth=1.6,
            capsize=3.0,
            color=color,
            zorder=3,
        )
        ax_b.text(
            b_val,
            y_pos[v] - 0.24,
            rf"${b_val:+.1f} \pm {b_sig:.1f}$ ppm",
            ha="center",
            va="top",
            fontsize=7.8,
            color=C_INK,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"V{v + 1}" for v in range(n_vis)])
    ax_b.invert_yaxis()
    ax_b.set_ylim(n_vis - 0.35, -0.65)
    pad = max(
        80.0,
        float(np.max(np.abs(result.b_hat_ppm) + result.sigma_b_ppm)) * 0.25,
    )
    b_max = float(np.max(np.abs(result.b_hat_ppm) + result.sigma_b_ppm)) + pad
    ax_b.set_xlim(-b_max, b_max)
    ax_b.set_xlabel(r"Inferred baseline offset $\hat{b}_j$ [ppm]")
    ax_b.set_title(r"Visit Photometric Offsets $\hat{b}_j$", loc="left")
    ax_b.grid(True, axis="x", color=C_GRID, linewidth=0.5, alpha=0.75)

    wl_500 = result.wl_500_um
    p_500 = result.p_hat_500_ppm
    sigma_p_500 = result.sigma_p_500_ppm
    ax_p.plot(
        wl_500,
        p_500,
        color=C_CERU,
        linewidth=1.8,
        label="Auxiliary reconstruction",
    )
    ax_p.fill_between(
        wl_500,
        p_500 - sigma_p_500,
        p_500 + sigma_p_500,
        color=C_CERU,
        alpha=0.18,
        label=r"Marginal $1\sigma$",
    )
    ax_p.set_xscale("log")
    ax_p.set_xlim(0.60, 5.30)
    ax_p.set_xlabel(r"Wavelength [$\mu$m]")
    ax_p.set_ylabel("Transit depth [ppm]")
    ax_p.set_title(
        r"Auxiliary planetary reconstruction $\hat{P}_{500}$", loc="left"
    )
    ax_p.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    ax_p.legend(fontsize=8)

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig


def plot_trappist1e_visits_overview(
    result: DecontaminationResult,
    *,
    save_dir: Path | str | None = None,
    stem: str = "trappist1e_visits_decontamination",
    show: bool = True,
) -> plt.Figure:
    """Plot raw visits, inferred effective stellar factors, and corrected spectra ``C``.

    Each row displays one JWST/NIRSpec PRISM visit of TRAPPIST-1e: raw depths
    versus native decontaminated depths ``C_{j,k}`` (left) and the effective
    chromatic contamination factor ``epsilon_eff`` with its 1-sigma band (right).
    """
    apply_gennie_style()
    wl = result.wl_um
    n_vis = result.y_obs_ppm.shape[0]
    fig, axes = plt.subplots(
        n_vis,
        2,
        figsize=(11.5, 2.35 * n_vis),
        sharex=True,
        constrained_layout=True,
    )
    if n_vis == 1:
        axes = np.asarray([axes])

    for v in range(n_vis):
        color = _VISIT_COLORS[v % len(_VISIT_COLORS)]
        label = (
            _VISIT_LABELS[v] if v < len(_VISIT_LABELS) else f"Visit {v + 1}"
        )
        ax_l, ax_r = axes[v, 0], axes[v, 1]

        ax_l.axhline(
            result.d_ref_ppm,
            color=C_GRAY,
            linestyle="--",
            linewidth=1.0,
            label=rf"$D_{{\rm ref}}$ = {result.d_ref_ppm:.0f} ppm",
        )
        ax_l.errorbar(
            wl,
            result.y_obs_ppm[v],
            yerr=result.y_err_ppm[v],
            fmt="o",
            markersize=2.6,
            elinewidth=0.7,
            color=C_GRAY_ERR,
            alpha=0.55,
            label="Raw visit",
            zorder=2,
        )
        ax_l.errorbar(
            wl,
            result.c_ppm[v],
            yerr=result.sigma_c_tot_ppm[v],
            fmt="o",
            markersize=3.0,
            elinewidth=0.9,
            color=color,
            label=(
                rf"GENNIE $C$ ($\chi^2_\nu$="
                f"{result.flat_visits_tot[v]['chi2_nu']:.2f})"
            ),
            zorder=3,
        )
        ax_l.set_xscale("log")
        ax_l.set_ylabel("Transit depth [ppm]")
        ax_l.set_title(
            rf"{label} ($\hat{{b}}_{v + 1}$ = {result.b_hat_ppm[v]:+.1f} ppm)",
            loc="left",
        )
        ax_l.grid(True, color=C_GRID, linewidth=0.5, alpha=0.7)
        format_plain_yaxis(ax_l)
        ax_l.legend(
            loc="upper right",
            fontsize=7.5,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
        )

        eps_v = result.eps_eff[v]
        sig_v = result.sigma_eps_eff_tot[v]
        ax_r.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=1.0)
        ax_r.fill_between(
            wl,
            eps_v - sig_v,
            eps_v + sig_v,
            color=color,
            alpha=0.22,
            linewidth=0,
        )
        ax_r.plot(
            wl,
            eps_v,
            color=color,
            linewidth=1.8,
            label=rf"$\hat{{\varepsilon}}_{{\rm eff,{v + 1}}}$",
        )
        ax_r.set_xscale("log")
        ax_r.set_ylabel(r"$\varepsilon_{\rm eff}$")
        ax_r.set_title(f"Inferred stellar factor (Visit {v + 1})", loc="left")
        ax_r.grid(True, color=C_GRID, linewidth=0.5, alpha=0.7)
        format_plain_yaxis(ax_r)
        ax_r.legend(
            loc="lower right",
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
        )

    for ax in axes[-1]:
        ax.set_xlabel(r"Wavelength [$\mu$m]")
        ax.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
        ax.set_xticklabels(["0.7", "1.0", "1.5", "2.0", "3.0", "4.0", "5.0"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set_xlim(0.60, 5.30)

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig


def plot_trappist1e_combined_spectrum(
    result: DecontaminationResult,
    *,
    gp_benchmark: dict[str, Any] | None = None,
    save_dir: Path | str | None = None,
    stem: str = "trappist1e_combined_spectrum",
    show: bool = True,
) -> plt.Figure:
    """Plot the combined 4-visit TRAPPIST-1e spectrum versus catalog baseline and GP."""
    apply_gennie_style()
    wl = result.wl_um
    fig, ax = plt.subplots(figsize=(9.5, 4.3), constrained_layout=True)

    ax.axhspan(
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
    ax.axhline(
        result.d_ref_ppm, color=C_GRAY, linestyle="--", linewidth=1.0, zorder=2
    )

    if gp_benchmark is not None and "gp_comb_wl_um" in gp_benchmark:
        gp_wl = np.asarray(gp_benchmark["gp_comb_wl_um"], dtype=np.float64)
        gp_ppm = (
            np.asarray(gp_benchmark["gp_comb_rel_ppm"], dtype=np.float64)
            + result.d_ref_ppm
        )
        gp_err = np.asarray(gp_benchmark["gp_comb_err_ppm"], dtype=np.float64)
        ax.errorbar(
            gp_wl,
            gp_ppm,
            yerr=gp_err,
            fmt="s",
            markersize=3.0,
            elinewidth=0.8,
            color=C_OCRE,
            alpha=0.75,
            label="Espinoza+25 FLATLINE GP (baseline-aligned)",
            zorder=3,
        )

    c_stat = result.flat_combined_tot
    ax.errorbar(
        wl,
        result.c_combined_ppm,
        yerr=result.sigma_c_combined_tot_ppm,
        fmt="o",
        markersize=3.8,
        elinewidth=1.1,
        capsize=1.5,
        color=C_COBA,
        label=(
            rf"GENNIE 4-visit $C$ ($\chi^2_\nu$ = {c_stat['chi2_nu']:.2f}, "
            rf"$p$ = {c_stat['p_value']:.3f})"
        ),
        zorder=4,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.60, 5.30)
    ax.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    ax.set_xticklabels(["0.7", "1.0", "1.5", "2.0", "3.0", "4.0", "5.0"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Wavelength [$\mu$m]")
    ax.set_ylabel("Transit depth [ppm]")
    ax.set_title(
        "TRAPPIST-1e: Combined 4-Visit Decontaminated Transmission Spectrum",
        color=C_INK,
    )
    ax.grid(True, color=C_GRID, linewidth=0.5, alpha=0.75)
    format_plain_yaxis(ax)
    ax.legend(
        loc="best",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    if save_dir is not None:
        export_figure_dual(fig, save_dir, stem, close=not show)
    return fig
