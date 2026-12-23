# Paper Figures and Supporting Data

This directory holds all **16 active PDF figures** from the ApJS manuscript (*"Revisiting the transmission spectra of TRAPPIST-1 planets: removing bidimensional stellar contamination via attention-based deep learning networks"*), renamed sequentially to match the compiled figure numbering in the paper.

Directly plottable numerical arrays are stored in a single uniform format (`.npz`, compressed NumPy archives, `~243 KB` total) inside [`data/`](data/). See [`data/README.md`](data/README.md) for the exact array names, shapes, and units for every file.

## Figure Index

| Paper Fig. | Section / Appendix | PDF File | Data / Reproduction Source |
| :--- | :--- | :--- | :--- |
| Fig. 1 | Section 4 | [`fig01_epsilon_eclipse_validation.pdf`](fig01_epsilon_eclipse_validation.pdf) | Full 2D simulator (`epsilon-eclipse` standalone release planned) |
| Fig. 2 | Section 4 | [`fig02_stellar_2d_heterogeneities.pdf`](fig02_stellar_2d_heterogeneities.pdf) | Full 2D simulator (`epsilon-eclipse` standalone release planned) |
| Fig. 3 | Section 6 | [`fig03_gennie_architecture.pdf`](fig03_gennie_architecture.pdf) | Schematic diagram of the GENNIE architecture |
| Fig. 4 | Section 6 | [`fig04_synthetic_examples_combined.pdf`](fig04_synthetic_examples_combined.pdf) | [`data/fig04_data.npz`](data/fig04_data.npz) |
| Fig. 5 | Section 8 | [`fig05_multivisit_convergence_radii.pdf`](fig05_multivisit_convergence_radii.pdf) | [`data/fig05_data.npz`](data/fig05_data.npz) |
| Fig. 6 | Section 9 | [`fig06_jwst_trappist1e_dreams.pdf`](fig06_jwst_trappist1e_dreams.pdf) | Live in [`notebooks/01_quickstart_trappist1e.ipynb`](../notebooks/01_quickstart_trappist1e.ipynb) & [`02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSV in [`data/decontaminated_spectra/trappist1e_gennie.csv`](../data/decontaminated_spectra/trappist1e_gennie.csv) |
| Fig. 7 | Section 9 | [`fig07_trappist1e_poseidon_retrieval.pdf`](fig07_trappist1e_poseidon_retrieval.pdf) | Input spectrum: [`data/decontaminated_spectra/trappist1e_gennie.csv`](../data/decontaminated_spectra/trappist1e_gennie.csv) (POSEIDON retrieval scripts planned for next release) |
| Fig. 8 | Section 9 | [`fig08_jwst_trappist1d_joint.pdf`](fig08_jwst_trappist1d_joint.pdf) | Live in [`notebooks/02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSV in [`data/decontaminated_spectra/trappist1d_gennie.csv`](../data/decontaminated_spectra/trappist1d_gennie.csv) |
| Fig. 9 | Section 9 | [`fig09_jwst_trappist1bc_backtoback.pdf`](fig09_jwst_trappist1bc_backtoback.pdf) | Live in [`notebooks/02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSVs in [`data/decontaminated_spectra/trappist1b_gennie.csv`](../data/decontaminated_spectra/trappist1b_gennie.csv) and [`trappist1c_gennie.csv`](../data/decontaminated_spectra/trappist1c_gennie.csv) |
| Fig. 10 | Appendix A | [`fig10_appendixA_stellar_grids_and_filters.pdf`](fig10_appendixA_stellar_grids_and_filters.pdf) | Stellar grid contrast comparison (full pipeline planned for next release) |
| Fig. 11 | Appendix B | [`fig11_appendixB_attention_anatomy.pdf`](fig11_appendixB_attention_anatomy.pdf) | Schematic diagram + embedded attention map from `gennie_trappist1_prism_v1.pt` |
| Fig. 12 | Appendix C.1 | [`fig12_appendixC_uncertainty_calibration.pdf`](fig12_appendixC_uncertainty_calibration.pdf) | [`data/fig12_data.npz`](data/fig12_data.npz) |
| Fig. 13 | Appendix C.2 | [`fig13_appendixC_ood_btsettl_mismatch.pdf`](fig13_appendixC_ood_btsettl_mismatch.pdf) | [`data/fig13_data.npz`](data/fig13_data.npz) |
| Fig. 14 | Appendix C.3 | [`fig14_appendixC_ood_n1_molecules.pdf`](fig14_appendixC_ood_n1_molecules.pdf) | [`data/fig14_data.npz`](data/fig14_data.npz) |
| Fig. 15 | Appendix C.4 | [`fig15_appendixC_coarse_bins_realistic_noise.pdf`](fig15_appendixC_coarse_bins_realistic_noise.pdf) | [`data/fig15_data.npz`](data/fig15_data.npz) |
| Fig. 16 | Appendix C.5 | [`fig16_appendixC_seven_planets_transfer_matrix.pdf`](fig16_appendixC_seven_planets_transfer_matrix.pdf) | [`data/fig16_data.npz`](data/fig16_data.npz) |
