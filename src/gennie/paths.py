"""Portable filesystem path resolution for the GENNIE inference package."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

GENNIE_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataPaths:
    """Resolved locations for model weights, observations, figures, and outputs.

    The module-level ``DEFAULT_PATHS`` serves the data loaders, model loader,
    and notebooks. By default it resolves paths relative to the repository
    root. Callers can supply explicit root, data, model, or output paths.

    Environment variables override defaults without editing source code:
      - ``GENNIE_DATA_DIR``: root directory containing ``observations/`` and
        ``decontaminated_spectra/``.
      - ``GENNIE_MODEL_PATH``: path to ``gennie_trappist1_prism_v1.pt``.
      - ``GENNIE_OUTPUT_DIR``: root directory for generated plots and exports.
    """

    root: Path = GENNIE_ROOT
    data_dir: Path = Path(
        os.environ.get("GENNIE_DATA_DIR", str(GENNIE_ROOT / "data"))
    )
    model_path: Path = Path(
        os.environ.get(
            "GENNIE_MODEL_PATH",
            str(
                GENNIE_ROOT
                / "model-parameters"
                / "gennie_trappist1_prism_v1.pt"
            ),
        )
    )
    output_dir: Path = Path(
        os.environ.get("GENNIE_OUTPUT_DIR", str(GENNIE_ROOT / "outputs"))
    )

    @property
    def configs_dir(self) -> Path:
        """Directory holding visual style JSON and Matplotlib style sheet."""
        return self.root / "configs"

    @property
    def style_path(self) -> Path:
        """Path to the publication Matplotlib style sheet."""
        return self.configs_dir / "gennie.mplstyle"

    @property
    def observations_dir(self) -> Path:
        """Directory holding published JWST/NIRSpec PRISM spectra."""
        return self.data_dir / "observations"

    @property
    def decontaminated_dir(self) -> Path:
        """Directory holding exported GENNIE decontaminated spectra (CSV)."""
        return self.data_dir / "decontaminated_spectra"

    @property
    def paper_figures_dir(self) -> Path:
        """Directory holding the 16 publication PDF figures from the paper."""
        return self.root / "paper_figures"

    @property
    def figure_data_dir(self) -> Path:
        """Directory holding compact numerical arrays behind paper figures."""
        return self.paper_figures_dir / "data"

    @property
    def quickstart_dir(self) -> Path:
        """Default output directory for quickstart notebook artifacts."""
        return self.output_dir / "quickstart"

    @property
    def science_dir(self) -> Path:
        """Default output directory for the JWST science-results notebook."""
        return self.output_dir / "science_results"


DEFAULT_PATHS = DataPaths()
