# Paper Figures and Supporting Data

These 16 PDFs match the files referenced by `manuscript-v1.tex` byte for byte. The repository filenames follow the order in the compiled manuscript. The last column gives the original names in the manuscript’s `figures/` directory.

Seven figures have supporting arrays in [NumPy format](data/README.md). The JWST notebooks rerun inference and produce their own plots. Use the archived PDFs for the manuscript layouts.

## Figure Index

| Paper Fig. | Section / Appendix | PDF file | Materials for reuse | Manuscript source PDF |
| :--- | :--- | :--- | :--- | :--- |
| Fig. 1 | Section 4 | [`fig01_epsilon_eclipse_validation.pdf`](fig01_epsilon_eclipse_validation.pdf) | PDF of the 2D simulator results | `fig02_multiplicative_2d_validation.pdf` |
| Fig. 2 | Section 4 | [`fig02_stellar_2d_heterogeneities.pdf`](fig02_stellar_2d_heterogeneities.pdf) | PDF of the 2D simulator results | `fig04_stellar_2d_heterogeneities.pdf` |
| Fig. 3 | Section 6 | [`fig03_gennie_architecture.pdf`](fig03_gennie_architecture.pdf) | Schematic diagram of the GENNIE architecture | `fig05_gennie_architecture.pdf` |
| Fig. 4 | Section 6 | [`fig04_synthetic_examples_combined.pdf`](fig04_synthetic_examples_combined.pdf) | [`data/fig04_data.npz`](data/fig04_data.npz) | `fig06_synthetic_examples_combined.pdf` |
| Fig. 5 | Section 8 | [`fig05_multivisit_convergence_radii.pdf`](fig05_multivisit_convergence_radii.pdf) | [`data/fig05_data.npz`](data/fig05_data.npz) | `fig09_multivisit_convergence_radii.pdf` |
| Fig. 6 | Section 9 | [`fig06_jwst_trappist1e_dreams.pdf`](fig06_jwst_trappist1e_dreams.pdf) | Notebook analysis in [`notebooks/01_quickstart_trappist1e.ipynb`](../notebooks/01_quickstart_trappist1e.ipynb) & [`02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSV in [`data/decontaminated_spectra/trappist1e_gennie.csv`](../data/decontaminated_spectra/trappist1e_gennie.csv) | `fig15_jwst_trappist1e_dreams.pdf` |
| Fig. 7 | Section 9 | [`fig07_trappist1e_poseidon_retrieval.pdf`](fig07_trappist1e_poseidon_retrieval.pdf) | Input spectrum: [`data/decontaminated_spectra/trappist1e_gennie.csv`](../data/decontaminated_spectra/trappist1e_gennie.csv) (retrieval input) | `fig15b_trappist1e_poseidon_retrieval.pdf` |
| Fig. 8 | Section 9 | [`fig08_jwst_trappist1d_joint.pdf`](fig08_jwst_trappist1d_joint.pdf) | Notebook analysis in [`notebooks/02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSV in [`data/decontaminated_spectra/trappist1d_gennie.csv`](../data/decontaminated_spectra/trappist1d_gennie.csv) | `fig16_jwst_trappist1d_joint.pdf` |
| Fig. 9 | Section 9 | [`fig09_jwst_trappist1bc_backtoback.pdf`](fig09_jwst_trappist1bc_backtoback.pdf) | Notebook analysis in [`notebooks/02_jwst_trappist1_science_results.ipynb`](../notebooks/02_jwst_trappist1_science_results.ipynb); CSVs in [`data/decontaminated_spectra/trappist1b_gennie.csv`](../data/decontaminated_spectra/trappist1b_gennie.csv) and [`trappist1c_gennie.csv`](../data/decontaminated_spectra/trappist1c_gennie.csv) | `fig17_jwst_trappist1bc_backtoback.pdf` |
| Fig. 10 | Appendix A | [`fig10_appendixA_stellar_grids_and_filters.pdf`](fig10_appendixA_stellar_grids_and_filters.pdf) | Stellar grid contrast comparison | `fig03_stellar_grids_and_filters.pdf` |
| Fig. 11 | Appendix B | [`fig11_appendixB_attention_anatomy.pdf`](fig11_appendixB_attention_anatomy.pdf) | Schematic diagram + embedded attention map from `gennie_trappist1_prism_v1.pt` | `fig18_intratransit_attention_anatomy.pdf` |
| Fig. 12 | Appendix C.1 | [`fig12_appendixC_uncertainty_calibration.pdf`](fig12_appendixC_uncertainty_calibration.pdf) | [`data/fig12_data.npz`](data/fig12_data.npz) | `fig10_uncertainty_calibration.pdf` |
| Fig. 13 | Appendix C.2 | [`fig13_appendixC_ood_btsettl_mismatch.pdf`](fig13_appendixC_ood_btsettl_mismatch.pdf) | [`data/fig13_data.npz`](data/fig13_data.npz) | `fig11_ood_btsettl_mismatch.pdf` |
| Fig. 14 | Appendix C.3 | [`fig14_appendixC_ood_n1_molecules.pdf`](fig14_appendixC_ood_n1_molecules.pdf) | [`data/fig14_data.npz`](data/fig14_data.npz) | `fig12_ood_n1_molecules.pdf` |
| Fig. 15 | Appendix C.4 | [`fig15_appendixC_coarse_bins_realistic_noise.pdf`](fig15_appendixC_coarse_bins_realistic_noise.pdf) | [`data/fig15_data.npz`](data/fig15_data.npz) | `fig13_coarse_bins_realistic_noise.pdf` |
| Fig. 16 | Appendix C.5 | [`fig16_appendixC_seven_planets_transfer_matrix.pdf`](fig16_appendixC_seven_planets_transfer_matrix.pdf) | [`data/fig16_data.npz`](data/fig16_data.npz) | `fig14_seven_planets_transfer_matrix.pdf` |
