# Notebooks

Two self-contained Jupyter notebooks illustrate how to run `GENNIE v1.0.0` with frozen weights (`model-parameters/gennie_trappist1_prism_v1.pt`):

1. **[`01_quickstart_trappist1e.ipynb`](01_quickstart_trappist1e.ipynb):** Step-by-step tutorial showing input formats, joint 4-visit decontamination of TRAPPIST-1e, visualization of inferred chromatic factors and offsets, native-bin algebraic correction, and export to POSEIDON `.dat` format.
2. **[`02_jwst_trappist1_science_results.ipynb`](02_jwst_trappist1_science_results.ipynb):** End-to-end science results across all eight published JWST/NIRSpec PRISM transits (TRAPPIST-1b, c, d, and e) with a single frozen model, including flat-baseline tests, $R = 10$ scale-height limits for TRAPPIST-1e, inter-visit consistency for TRAPPIST-1d, back-to-back stellar-factor verification for TRAPPIST-1b and 1c, and consistency checks against `data/decontaminated_spectra/*.csv`.

Before running either notebook, ensure the frozen checkpoint is staged locally:

```bash
python scripts/download_weights.py
```
