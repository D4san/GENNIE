# GENNIE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Software DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25566641-blue)](https://doi.org/10.5281/zenodo.25566641)

**General Exoplanet Neural Network for Inhomogeneity Extraction**

GENNIE uses a pretrained attention network to estimate stellar contamination and visit-level offsets in transmission spectroscopy. GENIE is the advanced successor to the [*General Denoising AutoEncoder* (G-DAE)](https://github.com/D4san/gdaespec) (pronnounced *JEH-dye*) and together they form a *squad* of models fighting against the *phantom menace* of transmission spectroscopy: stellar contamination. 

<div align="center">
  <img src="gallery/GENNIE-Logo-Original.webp" alt="GENNIE Concept" width="520"/>
</div>

The contents of this repository are presently focused on training data for transmission spectra gathered by JWST NIRSpec PRISM over 0.6–5.3 µm. In particular, the frozen model and data here are intended for the JWST analysis of TRAPPIST-1 b, c, d, and e.

## Manuscript and citation

> **Duque-Castaño, D. S., Zuluaga, J. I., & Flor-Torres, L. (2026).** *Revisiting the Transmission Spectra of TRAPPIST-1 Planets: Removing Bidimensional Stellar Contamination via Attention-based Deep Learning Networks.* [Manuscript PDF](manuscript/GENNIE-ApJS-manuscript.pdf)

If you use GENNIE or its corrected spectra in your research, cite the manuscript and the software version you used. The software citation is in [`CITATION.cff`](CITATION.cff).


<details>
<summary>Manuscript BibTeX</summary>

```bibtex
@unpublished{DuqueCastano2026_GENNIE,
  author = {Duque-Casta{\~n}o, David S. and Zuluaga, Jorge I. and Flor-Torres, Lauren},
  title  = {Revisiting the Transmission Spectra of {TRAPPIST-1} Planets:
            Removing Bidimensional Stellar Contamination via Attention-based Deep Learning Networks},
  year   = {2026},
  note   = {Manuscript}
}
```

</details>

## Start here

| I want to… | Open |
| --- | --- |
| Use the corrected TRAPPIST-1b, c, d, or e spectra | [Data and CSV schema](data/README.md) |
| Try the frozen model on four visits of TRAPPIST-1e | [Quickstart notebook](notebooks/01_quickstart_trappist1e.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/D4san/GENNIE/blob/main/notebooks/01_quickstart_trappist1e.ipynb) |
| Repeat the JWST inference for all four planets | [JWST results notebook](notebooks/02_jwst_trappist1_science_results.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/D4san/GENNIE/blob/main/notebooks/02_jwst_trappist1_science_results.ipynb) |
| Find a manuscript figure or reuse the arrays behind it | [Figure index](paper_figures/README.md) and [plot data guide](paper_figures/data/README.md) |

## Install and run

For Google Colab, open either notebook with its button above and run the setup cell. It installs GENNIE and downloads the checkpoint.

Use Python 3.10 or later. The reference environment is Python 3.12.7 and PyTorch 2.5.1. Open a terminal in the extracted archive or local checkout, next to `pyproject.toml`, and run:

```sh
python -m pip install -e ".[notebook]"
```

The complete archive includes the checkpoint. From a Git checkout, run `python scripts/download_weights.py` or copy the checkpoint from the archive as described in [Model parameters](model-parameters/README.md). Once the checkpoint is in place, verify it and open the notebooks.

```sh
python scripts/download_weights.py --verify-only
python -m jupyter lab notebooks
```

Select the Python environment where you installed GENNIE as the notebook kernel. CUDA is optional. To run the tests, install `".[dev]"` in editable mode as well and run `python -m pytest -q`.

## Run inference from Python

```python
from gennie import (
    decontaminate_campaign,
    load_gennie,
    load_trappist1e_dreams,
    planet_catalog_depth_and_sigma,
)

observations = load_trappist1e_dreams()
d_ref_frac, sigma_d_ref_frac, _ = planet_catalog_depth_and_sigma("e")
model, stats, _ = load_gennie()
result = decontaminate_campaign(
    model,
    stats,
    wl_um=observations["wl_um"],
    edges_um=observations["edges_um"],
    y_ppm=observations["y_ppm"],
    yerr_ppm=observations["yerr_ppm"],
    d_ref_ppm=d_ref_frac * 1e6,
    sigma_d_ref_ppm=sigma_d_ref_frac * 1e6,
)
print(result.format_summary())
result.export_poseidon_dat("outputs/trappist1e_gennie.dat")
```

## How GENNIE works

GENNIE estimates a stellar contamination factor and an additive offset for each visit. It corrects the observed transit depths on their original wavelength bins:

$$
C_{j,k} = \frac{y_{j,k} - \widehat b_j}{\widehat\varepsilon_{\mathrm{eff},j,k}}.
$$

For multiple visits, GENNIE combines the corrected spectra using inverse-variance weights. Use the corrected spectrum $C$ for atmospheric retrieval. The 500-bin planetary reconstruction is a model diagnostic. The reported uncertainties are marginal per bin and do not provide inter-bin covariance. The raw and corrected spectra use the same observations, so include only one in a given likelihood.

In the block diagram below we show the general architecture of GENNIE. For details please read the [companion manuscript](manuscript/GENNIE-ApJS-manuscript.pdf).

<div align="center">
  <img src="gallery/gennie_architecture.webp" alt="GENNIE architecture" width="800"/>
</div>

In the plots below we can see GENNIE in action. The figure shows a TRAPPIST-1e-sized synthetic campaign with 100 wavelength bins and 1, 2, or 4 visits. The top row compares the raw visit spectra $y_{\mathrm{obs}}$ with the corrected depths $C$ and the true planetary spectrum $P_{\mathrm{true}}$. The second row shows the recovered chromatic contamination factors $\widehat{\varepsilon}_{j,\lambda}$. The lower panels compare the combined planetary spectrum with the truth for an atmosphere and for a flat, airless control. Across these cases, the correction brings $\langle z^2\rangle$ close to 1 and recovers the underlying spectral shape. This example corresponds to [Figure 4](paper_figures/fig04_synthetic_examples_combined.pdf) of the [companion manuscript](manuscript/GENNIE-ApJS-manuscript.pdf).

<div align="center">
  <img src="gallery/synthetic_examples_combined.webp" alt="GENNIE synthetic decontamination examples" width="720"/>
</div>

## Repository guide

| Directory | Contents |
| --- | --- |
| [notebooks/](notebooks/README.md) | TRAPPIST-1e quickstart and JWST analysis for planets b, c, d and e. |
| [model-parameters/](model-parameters/README.md) | Frozen model and download instructions. |
| [data/](data/README.md) | Published observations and four corrected spectra. |
| [paper_figures/](paper_figures/README.md) | Manuscript figures and available plot data. |
| [src/gennie/](src/gennie/README.md) | Source guide for inference, network architecture, data loading and plotting. |
| [manuscript/](manuscript/GENNIE-ApJS-manuscript.pdf) | Manuscript PDF. |

Start with [inference.py](src/gennie/inference.py) to follow the calculation and [architecture.py](src/gennie/architecture.py) to inspect the network. The synthetic training pipeline, full benchmark regeneration, standalone $\epsilon$-ECLIPSE simulator and POSEIDON retrieval workflow are outside this release.

The [MIT license](LICENSE) applies to the code. See the [observation inventory](data/observations/README.md) for third-party data citations and terms.

## AI Disclosure

In developing this repository, the authors used OpenAI Codex and Google Gemini to assist with testing and debugging data-analysis code, automating large-scale scripts. The authors reviewed and verified all material prepared with these tools, checking the code, figures, and references against primary sources. The scientific ideas, project conception, methodology, architectural and design decisions, experimental design, and interpretations remain the authors' own original contributions. No AI tool is credited with authorship, and the authors take full responsibility for the accuracy and final content of this repository.

## License

This repository is released under the [MIT License](LICENSE).

Copyright (C) 2026-present Duque-Castaño, Zuluaga, and Flor-Torres.