"""TRAPPIST-1 physical and orbital catalog parameters (Agol et al. 2021)."""

from __future__ import annotations

from typing import NamedTuple

AGOL2021_DOI: str = "10.3847/PSJ/abd022"
TRAPPIST1_CATALOG_ID: str = "agol2021-tables-2-5-6-7-v1"

# Nominal IAU 2015 B3 radii [m] for exact geometric depth (R_p / R_*)^2.
R_EARTH_IAU_M: float = 6_378_100.0
R_SUN_IAU_M: float = 695_700_000.0

STAR_RADIUS_SOLAR: float = 0.1192
STAR_MASS_SOLAR: float = 0.0898
STAR_TEFF_K: float = 2566.0
STAR_LOGG_CGS: float = 5.2396
STAR_FEH_DEX: float = 0.04

# Nominal JWST/NIRSpec PRISM bandpass [um] used by GENNIE.
WL_BOUNDS_UM_DEFAULT: tuple[float, float] = (0.6, 5.3)
BIN_RESOLUTIONS_DEFAULT: tuple[int, ...] = (500, 300, 100, 50, 25)
PLANET_RADII_EARTH_DEFAULT: tuple[float, ...] = (
    0.780,
    0.850,
    0.920,
    1.040,
    1.130,
)


class PlanetParameters(NamedTuple):
    """Catalog properties for one TRAPPIST-1 planet from Agol et al. (2021).

    GENNIE inference uses ``d_ref_ppm``, the reference transit depth, and
    ``sigma_d_ref_ppm``, its one-sigma uncertainty. The other fields record
    the orbital and physical parameters for the observational analysis.
    """

    period_days: float
    radius_earth: float
    mass_earth: float
    semimajor_axis_au: float
    inclination_deg: float
    impact_param: float
    rp_over_rs: float
    rp_over_rs_err: float
    d_ref_ppm: float
    sigma_d_ref_ppm: float
    t14_min: float
    t14_sigma_min: float


TRAPPIST1_PLANETS: dict[str, PlanetParameters] = {
    "b": PlanetParameters(
        1.510826,
        1.116,
        1.374,
        0.01154,
        89.728,
        0.095,
        0.08590,
        0.00037,
        7378.0,
        64.0,
        36.06,
        0.11,
    ),
    "c": PlanetParameters(
        2.421937,
        1.097,
        1.308,
        0.01580,
        89.778,
        0.109,
        0.08440,
        0.00038,
        7123.0,
        64.0,
        42.03,
        0.13,
    ),
    "d": PlanetParameters(
        4.049219,
        0.788,
        0.388,
        0.02227,
        89.896,
        0.063,
        0.06063,
        0.00052,
        3676.0,
        63.0,
        48.87,
        0.24,
    ),
    "e": PlanetParameters(
        6.101013,
        0.920,
        0.692,
        0.02925,
        89.793,
        0.191,
        0.07079,
        0.00055,
        5012.0,
        78.0,
        55.76,
        0.26,
    ),
    "f": PlanetParameters(
        9.207540,
        1.045,
        1.039,
        0.03849,
        89.740,
        0.312,
        0.08040,
        0.00047,
        6465.0,
        76.0,
        62.85,
        0.25,
    ),
    "g": PlanetParameters(
        12.352446,
        1.129,
        1.321,
        0.04683,
        89.742,
        0.379,
        0.08692,
        0.00053,
        7555.0,
        92.0,
        68.24,
        0.28,
    ),
    "h": PlanetParameters(
        18.772866,
        0.755,
        0.326,
        0.06189,
        89.805,
        0.378,
        0.05809,
        0.00087,
        3375.0,
        101.0,
        76.16,
        0.56,
    ),
}

# Mapping between the 5 planetary radii used in training and comparable TRAPPIST-1 planets.
RADIUS_IDX_TO_PLANETS: dict[int, tuple[str, ...]] = {
    0: ("d", "h"),
    1: ("d", "e"),
    2: ("e",),
    3: ("f", "c"),
    4: ("g", "b"),
}


def geometric_transit_depth(
    planet_radius_earth: float = 0.920,
    star_radius_solar: float = STAR_RADIUS_SOLAR,
) -> float:
    """Compute dimensionless geometric transit depth ``(R_p / R_*)^2``.

    Parameters
    ----------
    planet_radius_earth : float
        Planet radius in nominal Earth radii (default ``0.920`` for TRAPPIST-1e).
    star_radius_solar : float
        Stellar radius in nominal solar radii (default ``0.1192`` for TRAPPIST-1).

    Returns
    -------
    float
        Dimensionless transit depth (multiply by ``1e6`` for ppm).
    """
    ratio = (float(planet_radius_earth) * R_EARTH_IAU_M) / (
        float(star_radius_solar) * R_SUN_IAU_M
    )
    return float(ratio * ratio)


D_REF_TRAPPIST1E: float = geometric_transit_depth(0.920, STAR_RADIUS_SOLAR)


def terrestrial_mass_from_radius(
    radius_earth: float,
    ref_radius_earth: float = 0.920,
    ref_mass_earth: float = 0.692,
) -> float:
    """Scale planet mass at constant bulk density relative to TRAPPIST-1e."""
    ratio = float(radius_earth) / float(ref_radius_earth)
    return float(ref_mass_earth) * (ratio**3)


def planet_catalog_depth_and_sigma(
    planet_key: str,
) -> tuple[float, float, float]:
    """Return dimensionless catalog depth, 1-sigma error, and relative error.

    Parameters
    ----------
    planet_key : str
        One of ``'b'``, ``'c'``, ``'d'``, ``'e'``, ``'f'``, ``'g'``, ``'h'``.

    Returns
    -------
    tuple[float, float, float]
        ``(d_ref, sigma_d_ref, sigma_d_ref / d_ref)`` in dimensionless transit-depth units.
    """
    key = planet_key.strip().lower()
    if key not in TRAPPIST1_PLANETS:
        raise ValueError(
            f"Unknown TRAPPIST-1 planet {planet_key!r}; expected one of b-h."
        )
    planet = TRAPPIST1_PLANETS[key]
    return (
        planet.d_ref_ppm * 1e-6,
        planet.sigma_d_ref_ppm * 1e-6,
        planet.sigma_d_ref_ppm / planet.d_ref_ppm,
    )
