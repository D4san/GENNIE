"""GENNIE: General Exoplanet Neural Network for Inhomogeneity Extraction."""

from .architecture import GENNIENet
from .catalog import (
    STAR_MASS_SOLAR,
    STAR_RADIUS_SOLAR,
    STAR_TEFF_K,
    TRAPPIST1_CATALOG_ID,
    TRAPPIST1_PLANETS,
    PlanetParameters,
    geometric_transit_depth,
    planet_catalog_depth_and_sigma,
)
from .inference import (
    DecontaminationResult,
    decontaminate_campaign,
    load_gennie,
)
from .observations import (
    load_trappist1bc_rathcke2025,
    load_trappist1d_piaulet2025,
    load_trappist1e_dreams,
)
from .paths import DEFAULT_PATHS, DataPaths

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_PATHS",
    "DataPaths",
    "DecontaminationResult",
    "GENNIENet",
    "PlanetParameters",
    "STAR_MASS_SOLAR",
    "STAR_RADIUS_SOLAR",
    "STAR_TEFF_K",
    "TRAPPIST1_CATALOG_ID",
    "TRAPPIST1_PLANETS",
    "__version__",
    "decontaminate_campaign",
    "geometric_transit_depth",
    "load_gennie",
    "load_trappist1bc_rathcke2025",
    "load_trappist1d_piaulet2025",
    "load_trappist1e_dreams",
    "planet_catalog_depth_and_sigma",
]
