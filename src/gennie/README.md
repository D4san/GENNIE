# GENNIE source guide

![GENNIE network architecture](../../paper_figures/fig03_gennie_architecture.png)

*Figure 3 from the manuscript. [Open the PDF](../../paper_figures/fig03_gennie_architecture.pdf).*

The [TRAPPIST-1e quickstart](../../notebooks/01_quickstart_trappist1e.ipynb) walks through a complete inference run.

## Follow an inference run

| Step | Where to look | What it does |
| --- | --- | --- |
| Load observations and the reference depth | [observations.py](observations.py), [catalog.py](catalog.py) | Read the observed depths, uncertainties and wavelength bins, and supply the catalog depth and its uncertainty. |
| Load the frozen model | `load_gennie()` in [inference.py](inference.py) | Load the trained network and the normalization statistics from the checkpoint. |
| Prepare the inputs | `decontaminate_campaign()` in [inference.py](inference.py), then `prepare_tokens()` in [architecture.py](architecture.py) | Convert depths from ppm to fractions and build four features per bin from wavelength, bin width, depth and uncertainty. |
| Run the network | `GENNIENet.forward()` in [architecture.py](architecture.py) | Encode each visit, share information across visits and predict the planetary spectrum, stellar factors and offsets. |
| Correct the measurements | `predict_with_uncertainty()` in [architecture.py](architecture.py), with `project_effective_factor_torch()` in [operators.py](operators.py) | Decode the network outputs, project the stellar factors onto the observed bins, compute corrected depths and propagate uncertainties. |
| Combine and export | `DecontaminationResult` in [inference.py](inference.py) | Access the per-visit spectra, the inverse-variance combination and the combined-spectrum export. |

## Read the network

The frozen model uses embeddings of width 768 and six attention heads per layer. In `GENNIENet.forward()`, follow these tensors in order.

1. `h_pool` is the summary of each visit. The token MLP embeds its four input features per bin, two spectral Transformer layers contextualize the bins, and mean pooling summarizes them.
2. `u_visit` combines each summary with the catalog depth and its uncertainty. Two `CosineVisitEncoderLayer` blocks turn these into contextual visit embeddings, `c_visit`. They use normalized queries and keys with a bounded scale per attention head.
3. `z_global` summarizes the campaign using the mean contextual embedding, the reference inputs and the visit count.
4. `decoder_p` uses `z_global` to predict one planetary spectrum on the 500-bin internal grid. `decoder_eps` combines `h_pool`, `c_visit` and `z_global` to predict one stellar factor spectrum per visit on that grid. `decoder_b` uses those same embeddings plus nine auxiliary features to predict one additive offset per visit.

`decode_predictions()` converts the standardized decoder outputs to physical quantities. The projection computes `eps_eff` as the ratio of the rebinned product of planetary depth and stellar factor to the rebinned planetary depth. The native-bin corrected spectrum is `C = (y - b) / eps_eff`. Use `c_combined_ppm` and `sigma_c_combined_tot_ppm` for the combined spectrum and its marginal uncertainty.

[paths.py](paths.py) defines `DataPaths`, which locates the checkpoint, observations and outputs. [plotting/](plotting/) renders the results used in the notebooks. The [architecture tests](../../tests/test_architecture_and_checkpoint.py) show how to check checkpoint loading and the effect of reordering visits.
