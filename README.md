# GENNIE

**General Exoplanet Neural Network for Inhomogeneity Extraction**

GENNIE uses a pretrained attention network to estimate stellar contamination and visit-level offsets in JWST/NIRSpec PRISM transmission spectra over 0.6–5.3 µm. This repository accompanies *Revisiting the transmission spectra of TRAPPIST-1 planets: removing bidimensional stellar contamination via attention-based deep learning networks* by Duque-Castaño, Zuluaga, and Flor-Torres.

## Start here

| I want to… | Open |
| --- | --- |
| Use the corrected TRAPPIST-1b, c, d, or e spectra | [Data and CSV schema](data/README.md) |
| Try the frozen model on four visits of TRAPPIST-1e | [Quickstart notebook](notebooks/01_quickstart_trappist1e.ipynb) |
| Repeat the JWST inference for all four planets | [JWST results notebook](notebooks/02_jwst_trappist1_science_results.ipynb) |
| Find a manuscript figure or its archived plot data | [Figure index](paper_figures/README.md) |
| Read or compile the manuscript source | [LaTeX manuscript](manuscript/manuscript-v1.tex) |

The `manuscript/` directory keeps the AASTeX source, bibliography, and figure files at one level for AAS submission. To compile locally, run `latexmk -pdf -outdir=../outputs/manuscript manuscript-v1.tex` from that directory.

## Install and run

Use Python 3.10 or later. The reference environment is Python 3.12.7 and PyTorch 2.5.1. Open a terminal in the extracted archive or local checkout, next to `pyproject.toml`, and run:

```sh
python -m pip install -e ".[notebook]"
python scripts/download_weights.py --verify-only
python -m jupyter lab notebooks
```

The archive includes the frozen checkpoint. For a Git checkout, obtain it as described in [Model parameters](model-parameters/README.md) before running the verification command. Select the Python environment where you installed GENNIE as the notebook kernel. CUDA is optional. To run the tests, install `".[dev]"` in editable mode as well and run `python -m pytest -q`.

## Run inference from Python

```python
from gennie import (
    decontaminate_campaign,
    load_gennie,
    load_trappist1e_dreams,
    planet_catalog_depth_and_sigma,
)

observations = load_trappist1e_dreams()
d_ref, sigma_d_ref, _ = planet_catalog_depth_and_sigma("e")
model, stats, _ = load_gennie()
result = decontaminate_campaign(
    model,
    stats,
    wl_um=observations["wl_um"],
    edges_um=observations["edges_um"],
    y_ppm=observations["y_ppm"],
    yerr_ppm=observations["yerr_ppm"],
    d_ref_ppm=d_ref * 1e6,
    sigma_d_ref_ppm=sigma_d_ref * 1e6,
)
print(result.format_summary())
result.export_poseidon_dat("outputs/trappist1e_gennie.dat")
```

The primary result is the corrected depth on each visit's native bins,
$C_{j,k} = (y_{j,k} - \widehat{b}_j)/\widehat{\varepsilon}_{\mathrm{eff},j,k}$.
The four CSVs contain the single-visit or inverse-variance combined $C$ and marginal per-bin uncertainties. An uncertainty column provides no inter-bin covariance. Use $C$ for atmospheric retrieval and keep the 500-bin reconstruction $\widehat{P}_{500}$ as a model diagnostic. The corrected and raw spectra share the same observations, so include only one of them in a given likelihood.

### Where the code lives

- [`observations.py`](src/gennie/observations.py) reads the published spectra and returns wavelengths, bin edges, transit depths, and uncertainties. [`catalog.py`](src/gennie/catalog.py) supplies the Agol et al. reference depths.
- [`inference.py`](src/gennie/inference.py) exposes `load_gennie()`, `decontaminate_campaign()`, and `DecontaminationResult`. Read `decontaminate_campaign()` first to follow the calculation from observations to corrected spectra.
- [`architecture.py`](src/gennie/architecture.py) defines the pretrained network and its input tokens, prediction heads, and Monte Carlo passes. [`operators.py`](src/gennie/operators.py) handles wavelength bins, their projections, the effective contamination factor, and inverse-variance combination.
- [`plotting/`](src/gennie/plotting/) turns the result objects into notebook plots. [`paths.py`](src/gennie/paths.py) documents where the package reads inputs and writes generated outputs.

## Scope and citation

Version 1.0.0 covers frozen inference, the observational analysis notebooks, four corrected spectra, 16 manuscript PDFs, and numerical arrays for seven figures. The [figure index](paper_figures/README.md) identifies the available materials for each figure. The synthetic training pipeline, full benchmark regeneration, standalone $\epsilon$-ECLIPSE simulator, and POSEIDON retrieval workflow remain outside this release.

If you use GENNIE or the corrected spectra, cite the matching software release and the accompanying manuscript. See [`CITATION.cff`](CITATION.cff) for author and version metadata. The [MIT license](LICENSE) applies to the source code. The [observation inventory](data/observations/README.md) gives the third-party data citations and terms.
