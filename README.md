# GENNIE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Software DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25566641-blue)](https://doi.org/10.5281/zenodo.25566641)

**General Exoplanet Neural Network for Inhomogeneity Extraction**

GENNIE uses a pretrained attention network to estimate stellar contamination and visit-level offsets in JWST/NIRSpec PRISM transmission spectra over 0.6–5.3 µm. This repository accompanies the manuscript and provides the code, frozen model and data for its JWST analysis of TRAPPIST-1 b, c, d and e.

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

## From observations to a corrected spectrum

Use [`decontaminate_campaign()`](src/gennie/inference.py#L194) as the entry point when reading the implementation. [Figure 3](paper_figures/fig03_gennie_architecture.pdf) shows how the two stages of attention feed the prediction heads.

1. **Read the spectra and reference depth.** [`load_trappist1e_dreams()`](src/gennie/observations.py#L65) reads the four published visits, drops non-finite rows and checks that the visits share a wavelength grid. It returns centers and edges in µm and depths and errors in ppm. [`planet_catalog_depth_and_sigma()`](src/gennie/catalog.py#L121) supplies the Agol et al. reference depth and its error as fractions. Multiply both by $10^6$ at the interface shown above.
2. **Load the frozen model.** [`load_gennie()`](src/gennie/inference.py#L128) returns the network, its training normalization statistics and metadata. The checkpoint defines the architecture and weights used by both notebooks.
3. **Prepare the inputs and run attention.** [`prepare_tokens()`](src/gennie/architecture.py#L586) encodes wavelength, bin width, depth relative to the reference and instrumental error for each observed bin. [`GENNIENet.forward()`](src/gennie/architecture.py#L474) first relates bins within each visit and then relates the visits. [`decode_predictions()`](src/gennie/architecture.py#L651) converts the three outputs into a shared auxiliary spectrum $\widehat P_{500}$, stellar factors $\widehat\varepsilon_{500}$ per visit, and offsets $\widehat b_j$ per visit.
4. **Correct the measured depths on their original bins.** [`build_rebin_matrix()`](src/gennie/operators.py#L122) constructs the projection $R$ from the internal grid to the observed bin edges. [`project_effective_factor_torch()`](src/gennie/operators.py#L221) computes $\widehat\varepsilon_{\mathrm{eff}}=R(\widehat P_{500}\,\widehat\varepsilon_{500})/R(\widehat P_{500})$. [`predict_with_uncertainty()`](src/gennie/architecture.py#L732) applies the correction to the measured depth:

   $$C_{j,k}=\frac{y_{j,k}-\widehat b_j}{\widehat\varepsilon_{\mathrm{eff},j,k}}.$$

5. **Propagate errors and combine visits.** The same function samples decoder dropout for epistemic uncertainty and perturbs the observed depths and catalog reference depth for aleatoric uncertainty. It combines the marginal uncertainty terms with instrumental error in quadrature. [`inverse_variance_combine()`](src/gennie/operators.py#L249) then combines the corrected visits bin by bin using their total errors. The two notebooks use 40 dropout passes and 30 input perturbations.
6. **Inspect or export the result.** [`DecontaminationResult`](src/gennie/inference.py#L25) keeps the raw spectra, the per-visit and combined corrections, and the model diagnostics. [`format_summary()`](src/gennie/inference.py#L62) shows the before/after flat-spectrum statistics. [`export_poseidon_dat()`](src/gennie/inference.py#L89) writes the combined native-bin spectrum, converting its depth and error from ppm to fractions.

The four [archived CSVs](data/README.md#csv-schema-decontaminated_spectracsv) report single-visit or combined $C$ with marginal per-bin errors. Use $C$ for atmospheric retrieval and treat $\widehat P_{500}$ as a model diagnostic. The CSVs provide no inter-bin covariance. The corrected and raw spectra share the same observations, so include only one of them in a given likelihood.

### What each notebook shows

| Example | What you can follow in the cells |
| --- | --- |
| [01 · TRAPPIST-1e quickstart](notebooks/01_quickstart_trappist1e.ipynb) | Inspects the DREAMS files and runs the Python example above. The notebook rebuilds $\widehat\varepsilon_{\mathrm{eff}}$ for one visit with the bin projection $R$, then recomputes $C$ for all visits and checks their inverse-variance combination before the POSEIDON export. |
| [02 · JWST science results](notebooks/02_jwst_trappist1_science_results.ipynb) | Adds [`load_trappist1d_piaulet2025()`](src/gennie/observations.py#L187) and [`load_trappist1bc_rathcke2025()`](src/gennie/observations.py#L258) and calls the same `decontaminate_campaign()` for each planet. The cells show the $R\approx10$ sensitivity estimate for 1e, use [`compute_intervisit_metrics()`](src/gennie/observations.py#L324) for 1d and compare the 1b and 1c stellar factors. A separate table checks the bins and compares $C$ and $\sigma_{C,\mathrm{tot}}$ with the archived CSVs. |

The quickstart uses `plot_trappist1e_raw_visits()`, `plot_trappist1e_gennie_outputs()` and `plot_trappist1e_combined_spectrum()`. The science notebook reuses the combined-spectrum plot and adds `plot_trappist1d_decontamination()`, `plot_trappist1bc_back_to_back()` and `plot_jwst_system_overview()`. These functions draw the data and results prepared in the cells. [Plotting code](src/gennie/plotting/)

The archived 1e retrieval input used 1,000 Monte Carlo passes and reports wavelengths at the midpoints of the bin edges. The notebooks use the wavelengths tabulated in the DREAMS files with the same bin widths. [`DataPaths`](src/gennie/paths.py#L13) defines where the examples read data and weights and write outputs.

## Release scope

Version 1.0.0 covers frozen inference, the observational analysis notebooks, four corrected spectra, 16 manuscript figures in PDF and numerical arrays for seven figures. The [figure index](paper_figures/README.md) identifies the material available for each figure. The synthetic training pipeline, full benchmark regeneration, standalone $\epsilon$-ECLIPSE simulator, and POSEIDON retrieval workflow remain outside this release.

The [MIT license](LICENSE) applies to the source code. The [observation inventory](data/observations/README.md) gives the third-party data citations and terms.

## AI Disclosure

In developing this repository, the authors used OpenAI Codex and Google Gemini to assist with testing and debugging data-analysis code, automating large-scale scripts. The authors reviewed and verified all material prepared with these tools, checking the code, figures, and references against primary sources. The scientific ideas, project conception, methodology, architectural and design decisions, experimental design, and interpretations remain the authors' own original contributions. No AI tool is credited with authorship, and the authors take full responsibility for the accuracy and final content of this repository.
