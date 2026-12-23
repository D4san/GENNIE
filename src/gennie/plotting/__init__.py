"""Publication-grade plotting helpers for GENNIE inference and science notebooks."""

from .quickstart_plots import (
    plot_trappist1e_combined_spectrum,
    plot_trappist1e_gennie_outputs,
    plot_trappist1e_raw_visits,
    plot_trappist1e_visits_overview,
)
from .science_plots import (
    plot_jwst_system_overview,
    plot_trappist1bc_back_to_back,
    plot_trappist1d_decontamination,
)
from .style import (
    C_BERM,
    C_BERM_A,
    C_CERU,
    C_CERU_A,
    C_COBA,
    C_COBA_A,
    C_GRAY,
    C_GRAY_ERR,
    C_GRID,
    C_INK,
    C_OCRE,
    C_OCRE_A,
    apply_gennie_style,
    export_figure_dual,
    format_plain_yaxis,
)

__all__ = [
    "C_BERM",
    "C_BERM_A",
    "C_CERU",
    "C_CERU_A",
    "C_COBA",
    "C_COBA_A",
    "C_GRAY",
    "C_GRAY_ERR",
    "C_GRID",
    "C_INK",
    "C_OCRE",
    "C_OCRE_A",
    "apply_gennie_style",
    "export_figure_dual",
    "format_plain_yaxis",
    "plot_jwst_system_overview",
    "plot_trappist1bc_back_to_back",
    "plot_trappist1d_decontamination",
    "plot_trappist1e_combined_spectrum",
    "plot_trappist1e_gennie_outputs",
    "plot_trappist1e_raw_visits",
    "plot_trappist1e_visits_overview",
]
