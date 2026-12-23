"""Shared Matplotlib visual style and export helpers for GENNIE figures."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib as mpl

# Keep Jupyter's inline backend when running inside IPython/ipykernel; use Agg for scripts.
if (
    "ipykernel" not in sys.modules
    and "inline" not in matplotlib.get_backend().lower()
):
    matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

from ..paths import DEFAULT_PATHS  # noqa: E402

# Official 4 primary + 4 opaque auxiliary colors (colorblind-safe palette).
C_OCRE: str = "#B37D1F"
C_BERM: str = "#B32A0E"
C_COBA: str = "#1616B3"
C_CERU: str = "#1084B3"
C_OCRE_A: str = "#AB8F5E"
C_BERM_A: str = "#B46556"
C_COBA_A: str = "#5A5AB0"
C_CERU_A: str = "#5798B3"
C_INK: str = "#1A1D21"
C_GRAY: str = "#3B4048"
C_GRAY_ERR: str = "#5A6270"
C_GRID: str = "#D4D8DE"

AGOL21_1E_D_PPM: float = 5012.0
AGOL21_1E_SIG_PPM: float = 78.0


def apply_gennie_style() -> None:
    """Apply ``configs/gennie.mplstyle`` (serif STIX, white background, print-ready fonts)."""
    if DEFAULT_PATHS.style_path.exists():
        plt.style.use(DEFAULT_PATHS.style_path)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def format_plain_yaxis(ax: plt.Axes) -> None:
    """Format y-axis ticks as plain numbers without scientific offset strings."""
    fmt = ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)


def get_nested(mapping: dict[str, Any], *keys: Any) -> Any:
    """Retrieve a nested dict value trying both exact and stringified keys."""
    cur: Any = mapping
    for key in keys:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, dict) and str(key) in cur:
            cur = cur[str(key)]
        else:
            raise KeyError(f"Key path {keys!r} missing at {key!r}.")
    return cur


def export_figure_dual(
    fig: plt.Figure,
    out_dir: Path | str,
    stem: str,
    *,
    bbox_tight: bool = True,
    close: bool = True,
) -> list[Path]:
    """Save a figure as both 300 dpi PNG and vector PDF."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    if bbox_tight:
        ctx = mpl.rc_context({})
        save_kw: dict[str, Any] = {"bbox_inches": "tight"}
    else:
        ctx = mpl.rc_context({"savefig.bbox": "standard"})
        save_kw = {}

    png_path = target / f"{stem}.png"
    pdf_path = target / f"{stem}.pdf"
    with ctx:
        fig.savefig(png_path, dpi=300, **save_kw)
        fig.savefig(pdf_path, **save_kw)
    if close:
        plt.close(fig)
    return [png_path, pdf_path]
