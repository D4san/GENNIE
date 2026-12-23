# Figure Plot Data (`.npz`)

These seven compressed NumPy archives contain plot data for the figures identified in the [figure index](../README.md). Load them with `numpy.load(..., allow_pickle=False)`. Key suffixes `_um`, `_ppm`, and `_pct` indicate micrometres, parts per million, and percent. Stellar factors (`eps`) and their uncertainties without a unit suffix are dimensionless. The `chi2` and `z` statistics are dimensionless. The `resolutions` and `j_values` axes count wavelength bins and visits, respectively.

## Quick Plot Example

```python
import matplotlib.pyplot as plt
import numpy as np

# Example 1: Coarse-binning sweep from Fig. 15
with np.load("paper_figures/data/fig15_data.npz", allow_pickle=False) as d15:
    plt.plot(d15["sweep_inv_n"], d15["sweep_rmse_eps_pct"], "o-", label="All")
    plt.plot(d15["sweep_inv_n"], d15["sweep_rmse_eps_compensated_pct"], "s--", label="IR compensated")
    plt.xticks(d15["sweep_inv_n"], d15["sweep_n_bins"])
plt.xlabel("Input N [bins] (linear in 1/N)")
plt.ylabel("RMSE(eps_hat) [%]")
plt.legend()
plt.show()

# Example 2: 7-planet airless chi2_nu_tot matrix from Fig. 16
with np.load("paper_figures/data/fig16_data.npz", allow_pickle=False) as d16:
    print(d16["planets"])                    # ['b' 'c' 'd' 'e' 'f' 'g' 'h']
    print(d16["airless_chi2_nu_tot"].shape)  # (7 planets, 6 bin counts, 4 visit counts)
```

## Archive Contents

| File | Size | Description and Key Axes |
| :--- | :---: | :--- |
| [`fig04_data.npz`](fig04_data.npz) | `102 KB` | Synthetic 4-visit atmospheric (`atm_*`) and flat (`flat_*`) examples at `N=100` for `J=1, 2, 4`: `wl_500_um`, `wl_100_um`, `sigma_inst_100_ppm`, `eps_true_4x500`, `b_true_4_ppm`, `p_atm_true_500_ppm`, `p_flat_true_500_ppm`, and `{atm,flat}_j{1,2,4}_{c_ppm,sigma_c_ppm,p_hat_ppm,sigma_p_ppm,eps_hat,sigma_eps}`. |
| [`fig05_data.npz`](fig05_data.npz) | `4.6 KB` | Synthetic multi-visit convergence grid of shape `(3, 5)` for `j_values=[1, 2, 4]` x `resolutions=[25, 50, 100, 300, 500]`: `ec_p_median_ppm`, `ec_p_p16_ppm`, `ec_p_p84_ppm`, `ec_p_noiseless_median_ppm`, `eps_rmse_pct`, `eps_noiseless_pct`, `ec_raw_nf_median_ppm`, `ec_c_nf_median_ppm`, `ec_c_nf_p16_ppm`, `ec_c_nf_p84_ppm`, `ec_c_nf_noiseless_median_ppm`, `z_pre`, `z_post`, `sigma_median_ppm`. |
| [`fig12_data.npz`](fig12_data.npz) | `21 KB` | Uncertainty budget at `J=4` for `n500_*` and `n100_*` (`wl_um`, `sigma_inst_ppm`, `sigma_eps_epi_ppm`, `sigma_eps_ale_ppm`, `sigma_b_ppm`, `sigma_tot_ppm`, `abs_error_ppm`), plus empirical coverage grids `(2, 3)` for `cov_resolutions=[100, 500]` x `cov_j_values=[1, 2, 4]` (`cov68_tot_pct`, `cov95_tot_pct`, `cov68_inst_pct`, `cov95_inst_pct`, `chi2_nu_tot`, `chi2_nu_inst`). |
| [`fig13_data.npz`](fig13_data.npz) | `50 KB` | OOD `BT-Settl` mismatch: `wl_500_um`, `p_true_ppm`, `sphinx_ref_j4_rmse_eps_pct`, representative examples `{logg50,logg55,hot3500}_{eps_true,eps_hat,sigma_eps,p_hat_ppm,y_raw_4v_ppm,c_4v_ppm,sigma_inst_4v_ppm,chi2_pre,chi2_post_tot,ec_p_ppm,ec_c_nf_ppm}`, and `(3, 3)` population arrays (`scenarios` x `j_values=[1, 2, 4]`): `rmse_eps_pct_3x3`, `chi2_pre_3x3`, `chi2_tot_3x3`. |
| [`fig14_data.npz`](fig14_data.npz) | `38 KB` | Counterfactual `N+1` molecular preservation (`O3` with 6 VMR levels and `N2O` with 5 VMR levels): `wl_500_um`, `base_ppm`, and `{O3,N2O}_{log10_vmr,base_ppm,spectra_ppm,delta_ppm,transfer_c_pct,transfer_p_pct,chi2_c,chi2_p}`. |
| [`fig15_data.npz`](fig15_data.npz) | `4.5 KB` | Coarse-binning sweep (`J=1`, `sweep_n_bins=[500, 100, 50, 30, 24, 20, 15]`, `sweep_inv_n`, `sweep_rmse_eps_pct`, `sweep_rmse_eps_compensated_pct`, `sweep_ec_c_nf_{median,p16,p84}_ppm`, `sweep_ec_p_{median,p16,p84}_ppm`) and 7-profile noise stress `(2, 7)` for `stress_n_bins=[50, 24]` x `stress_profile_labels=['I'..'VII']` (`stress_ec_c_nf_median_ppm`, `stress_ec_p_median_ppm`, `stress_rmse_eps_pct`, `stress_chi2_nu_inst`). |
| [`fig16_data.npz`](fig16_data.npz) | `22 KB` | 7-planet transfer matrices of shape `(7, 6, 4)` for `planets=['b'..'h']` x `resolutions=[500, 300, 100, 50, 25, 15]` x `j_values=[1, 2, 3, 4]`: `{airless,atmosphere}_{chi2_nu_tot,rmse_eps_pct,ec_c_median_ppm,ec_p_median_ppm,ec_c_rms_ppm,ec_p_rms_ppm,cov68_tot_pct,cov95_tot_pct}`. |
