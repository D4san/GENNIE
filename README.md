# GENNIE

**General Exoplanet Neural Network for Inhomogeneity Extraction**

`GENNIE` is a hierarchical attention neural network designed to decontaminate multi-visit JWST/NIRSpec PRISM transmission spectra ($0.6\text{--}5.3\;\mu\mathrm{m}$) affected by the transit light source effect (TLSE) and visit-level photometric offsets without per-target retraining.

This `v1.0.0` release accompanies the submitted ApJS paper *"Revisiting the transmission spectra of TRAPPIST-1 planets: removing bidimensional stellar contamination via attention-based deep learning networks"* (Duque-Castaño, Zuluaga, & Flor-Torres). It provides the frozen inference package, model weights (via GitHub Release and Zenodo), all 16 paper figures with compact supporting numerical arrays, the published JWST observations analyzed in the paper, clean decontaminated spectra for TRAPPIST-1b, c, d, and e, and two executed Jupyter notebooks.

## Scientific Products

For each visit $j \in \{1, \dots, J\}$ and native spectral bin $k \in \{1, \dots, N\}$, GENNIE models the observed transit depth as:

$$y_{j,k} = \varepsilon_{\mathrm{eff},j,k}\,P_k + b_j + \eta_{j,k},$$

and returns:

1. **Native-bin decontaminated spectrum ($C_{j,k}$, primary science product):**
   $$C_{j,k} = \frac{y_{j,k} - \widehat{b}_j}{\widehat{\varepsilon}_{\mathrm{eff},j,k}},$$
   evaluated directly on the observational bins with propagated marginal uncertainties (`sigma_c_tot_ppm`). Noisy negative depths are preserved without clipping.
2. **Effective chromatic contamination factor ($\widehat{\varepsilon}_{\mathrm{eff},j,k}$):** the ratio of contaminated to clean transit depth integrated across each native bin, plus the underlying 500-bin stellar curve $\widehat{\varepsilon}_{j}$.
3. **Baseline offset ($\widehat{b}_j$) and auxiliary spectrum ($\widehat{P}_{500}$):** $\widehat{P}_{500}$ is an internal diagnostic reconstruction constrained to the training chemistry library. Never treat $\widehat{P}_{500}$, $C$, and the raw visits as independent observations in a retrieval.

## Repository Layout

```text
GENNIE/
|-- README.md
|-- LICENSE                         # MIT code license + third-party data notice
|-- CITATION.cff                    # Machine-readable citation metadata
|-- pyproject.toml                  # Minimal inference package configuration
|-- requirements.txt                # Runtime dependencies
|-- configs/                        # Matplotlib style and colorblind-safe palette
|-- model-parameters/               # Target folder for gennie_trappist1_prism_v1.pt
|-- scripts/
|   `-- download_weights.py         # Downloads and SHA-256-verifies frozen weights
|-- src/gennie/                     # Clean inference, catalog, operators, and plotting
|-- data/
|   |-- observations/               # Published JWST/NIRSpec PRISM inputs (1b, 1c, 1d, 1e)
|   `-- decontaminated_spectra/     # One uniform CSV per planet (b, c, d, e)
|-- paper_figures/
|   |-- fig01_*.pdf ... fig16_*.pdf # All 16 active PDF figures in paper order
|   `-- data/                       # Compact JSON/NPZ arrays behind paper figures
|-- notebooks/
|   |-- 01_quickstart_trappist1e.ipynb
|   `-- 02_jwst_trappist1_science_results.ipynb
`-- tests/                          # Unit, checkpoint, and JWST parity tests
```

## Quick Setup (3 Steps)

Requires Python 3.10+ (tested on Python 3.12.7 with PyTorch 2.5.1).

```bash
git clone https://github.com/D4san/GENNIE.git
cd GENNIE
pip install -e ".[notebook]"
python scripts/download_weights.py
```

The checkpoint `gennie_trappist1_prism_v1.pt` (`103.68 MB`, SHA-256 `231703a22ee4c7c550cc0098f18b84ef414f91f88fa31a5ffff87155ffb12eee`) exceeds GitHub's 100 MB Git file limit, so it is distributed as a GitHub Release asset and inside the Zenodo archive rather than committed directly to Git. See [`model-parameters/README.md`](model-parameters/README.md).

## Minimal Python Usage

```python
from gennie import (
    DEFAULT_PATHS,
    decontaminate_campaign,
    load_gennie,
    load_trappist1e_dreams,
    planet_catalog_depth_and_sigma,
)

dreams = load_trappist1e_dreams()
d_ref, sigma_d_ref, _ = planet_catalog_depth_and_sigma("e")

model, stats, _ = load_gennie(DEFAULT_PATHS.model_path)
result = decontaminate_campaign(
    model,
    stats,
    wl_um=dreams["wl_um"],
    edges_um=dreams["edges_um"],
    y_ppm=dreams["y_ppm"],
    yerr_ppm=dreams["yerr_ppm"],
    d_ref_ppm=d_ref * 1e6,
    sigma_d_ref_ppm=sigma_d_ref * 1e6,
)
print(result.format_summary())
result.export_poseidon_dat("outputs/trappist1e_gennie.dat")
```

## Included Scientific Products and Figures

- **Notebooks:** Start with [`01_quickstart_trappist1e.ipynb`](notebooks/01_quickstart_trappist1e.ipynb) to learn the API, then open [`02_jwst_trappist1_science_results.ipynb`](notebooks/02_jwst_trappist1_science_results.ipynb) to reproduce the JWST analysis across TRAPPIST-1b, c, d, and e.
- **Decontaminated Spectra:** Ready-to-use CSVs (`wavelength_um,half_width_um,depth_ppm,sigma_tot_ppm`) are located in [`data/decontaminated_spectra/`](data/decontaminated_spectra/). See [`data/README.md`](data/README.md) for format details and third-party data citations.
- **Paper Figures:** All 16 PDF figures and compact, directly plottable `.npz` data archives (`~243 KB` total) are indexed in [`paper_figures/README.md`](paper_figures/README.md).

## Running Tests

```bash
pytest -q
```

## Roadmap (Upcoming Releases)

This initial `v1.0.0` release focuses on fast, clean inference and access to the paper's key scientific products. Planned follow-up updates include:

1. **Full training and validation pipelines:** scripts and notebooks to regenerate synthetic multi-visit campaigns, train `GENNIE` from scratch, reproduce out-of-distribution tests (`BT-Settl`, excluded $N+1$ molecules, coarse bins and correlated noise, and the 7-planet transfer matrix), and rebuild all paper figures.
2. **Standalone `epsilon-eclipse` Python library:** a lightweight, separate open-source package (`pip install epsilon-eclipse`, with no PyTorch dependency) exposing the bidimensional $\epsilon$-`ECLIPSE` stellar contamination model for general exoplanet studies, released under the MIT License preserving Viktor Y. D. Sumida's original MIT notice for `ECLIPSE-Xlambda`.

## Citation

If you use `GENNIE`, its weights, or the decontaminated TRAPPIST-1 spectra, please cite:

- Duque-Castaño, D. S., Zuluaga, J. I., & Flor-Torres, L. (2026), *"Revisiting the transmission spectra of TRAPPIST-1 planets: removing bidimensional stellar contamination via attention-based deep learning networks"*, ApJS (submitted).
- Software and weights archive: Zenodo DOI `10.5281/zenodo.XXXXXXX` (placeholder until DOI reservation is finalized).

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff).

## License

The `GENNIE` source code is released under the [MIT License](LICENSE). Published observational spectra inside `data/observations/` remain subject to their original authors' licenses and citation terms (see [`data/README.md`](data/README.md)).
