# Data Directory

This directory contains the published JWST/NIRSpec PRISM spectra analyzed in the paper and the resulting decontaminated spectra produced by frozen `GENNIE v1.0.0`.

## Structure

- [`observations/`](observations/): Published raw spectra used as inputs to GENNIE (`~47 KB` total). See [`observations/README.md`](observations/README.md) for a file-by-file attribution table with journal citations, DOIs, and Zenodo records.
  - `trappist-1b/T1b_2024-07-09_Rathcke2025_PRISM.txt` (362 bins, 1 visit)
  - `trappist-1c/T1c_2024-07-09_Rathcke2025_PRISM.txt` (362 bins, 1 visit)
  - `trappist-1d/T1d_2022-11-05_2022-11-09_PiauletGhorayeb2025_TableB2.csv` (24 bins, 2 visits)
  - `trappist-1e/T1e_*.txt` (67 bins, 4 DREAMS visits)
  - `trappist-1e/gp-decontaminated/tspectra_decontaminated_corrected_flat_JWST-CLR-R10000.txt` (published combined FLATLINE GP benchmark spectrum for visual comparison)
- `decontaminated_spectra/`: One clean, uniform CSV file per planet containing the native-bin decontaminated spectrum `C` (or inverse-variance combination across visits) with total propagated marginal uncertainties.
  - `trappist1b_gennie.csv` (362 bins, 1 visit)
  - `trappist1c_gennie.csv` (362 bins, 1 visit)
  - `trappist1d_gennie.csv` (24 bins, 2 visits combined)
  - `trappist1e_gennie.csv` (67 bins, 4 visits combined, 1000 MC passes used in the POSEIDON retrievals)

## CSV Schema (`decontaminated_spectra/*.csv`)

Every file uses the same four numeric columns (with `#` metadata comment headers):

| Column | Units | Description |
| :--- | :--- | :--- |
| `wavelength_um` | um | Native bin center wavelength |
| `half_width_um` | um | Half bin width (`delta_lambda / 2`) |
| `depth_ppm` | ppm | Decontaminated transit depth `C` (`10^-6`) |
| `sigma_tot_ppm` | ppm | Total marginal 1-sigma uncertainty (instrumental + epistemic + aleatoric in quadrature) |

To convert into dimensionless transit-depth fractions `(R_p / R_*)^2` (for example, when loading into `POSEIDON`), multiply `depth_ppm` and `sigma_tot_ppm` by `1e-6`.

## Important Scientific Usage Note

Always treat the native-bin decontaminated spectrum `C` (in `decontaminated_spectra/*.csv`) as the primary science product. Do **not** combine `C`, the auxiliary diagnostic reconstruction `P_hat`, and the raw visits as independent datasets inside a single atmospheric retrieval, as they derive from the same underlying photons. Note also that `sigma_tot_ppm` reports marginal per-bin uncertainties rather than a full inter-bin covariance matrix.

## Third-Party Data Attribution

The raw observational files inside `observations/` are redistributed solely for reproducibility and are **not** covered by the MIT License of the GENNIE software. Please cite their primary publications and data archives:

- **TRAPPIST-1e (DREAMS, 4 visits + FLATLINE GP benchmark):** Espinoza et al. (2025), *ApJL*, 990, L52 (`doi:10.3847/2041-8213/adf42e`, `arXiv:2509.05414`); data archive on Zenodo (`doi:10.5281/zenodo.16125662`) and GitHub (`nespinoza/TRAPPIST-1e-GTO-2025`).
- **TRAPPIST-1d (2 visits):** Piaulet-Ghorayeb et al. (2025), *ApJ*, 989, 181 (`doi:10.3847/1538-4357/adf207`, `arXiv:2508.08416`, Table B2; CC BY 4.0).
- **TRAPPIST-1b and 1c (back-to-back transits):** Rathcke et al. (2025), *ApJL*, 979, L19 (`doi:10.3847/2041-8213/ada5c7`, `arXiv:2412.16541`); data archive on Zenodo (`doi:10.5281/zenodo.14644472`; CC BY 4.0).
- **Catalog geometric reference depths and orbital parameters:** Agol et al. (2021), *PSJ*, 2, 1 (`doi:10.3847/PSJ/abd022`, Tables 2, 5, 6, and 7).
