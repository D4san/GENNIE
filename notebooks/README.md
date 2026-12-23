# Notebooks

Install GENNIE from the [repository root](../README.md#install-and-run), verify the [frozen checkpoint](../model-parameters/README.md), and select the same Python environment in Jupyter. Run each notebook from top to bottom:

1. **[`01_quickstart_trappist1e.ipynb`](01_quickstart_trappist1e.ipynb):** Step-by-step tutorial showing input formats, joint 4-visit decontamination of TRAPPIST-1e, visualization of inferred chromatic factors and offsets, native-bin algebraic correction, and export to POSEIDON `.dat` format.
2. **[`02_jwst_trappist1_science_results.ipynb`](02_jwst_trappist1_science_results.ipynb):** Applies the same checkpoint to all eight transits of TRAPPIST-1b, c, d, and e. It compares flat-baseline statistics, estimates scale-height sensitivity for 1e, checks agreement between the visits of 1d, and compares the inferred stellar factors for 1b and 1c.

Both notebooks use 40 epistemic and 30 aleatoric Monte Carlo passes. The archived TRAPPIST-1e retrieval input used 1,000 passes. The Jupyter plots let you inspect the analysis, and the [paper figure index](../paper_figures/README.md) gives the exact PDFs used in the manuscript. New plots and retrieval exports are written to `outputs/`.
