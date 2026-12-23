# Model Parameters

This directory stores the frozen PyTorch checkpoint used throughout the paper:

- **Filename:** `gennie_trappist1_prism_v1.pt`
- **Size:** `108,711,734` bytes (`103.68 MiB`)
- **SHA-256:** `231703a22ee4c7c550cc0098f18b84ef414f91f88fa31a5ffff87155ffb12eee`
- **Architecture:** `GENNIENet` (`27,154,571` parameters, `130` state tensors, `d_model = 768`, `nhead = 6`, 2 spectral layers, 2 bounded-cosine visit layers)
- **Training checkpoint:** `best_epoch = 25`, `u_sig_mode = "log"`

## Get the checkpoint

The frozen model is available in two places:

- **Zenodo:** [Download the complete GENNIE 1.0.0 archive](https://zenodo.org/records/25566641/files/GENNIE-1.0.0.zip?download=1). The checkpoint is inside `GENNIE-1.0.0/model-parameters/`. The [Zenodo record](https://doi.org/10.5281/zenodo.25566641) provides the software citation.
- **GitHub:** [Download the checkpoint directly](https://github.com/D4san/GENNIE/releases/download/v1.0.0/gennie_trappist1_prism_v1.pt) from the v1.0.0 release.

Git checkouts obtain the checkpoint separately because its size exceeds GitHub's 100 MiB per-file limit. To download and verify the GitHub release asset automatically, run this from the checkout root:

```bash
python scripts/download_weights.py
```

If you download the Zenodo archive, extract it and copy its checkpoint into this directory. Verify either copy from the repository root:

```bash
python scripts/download_weights.py --verify-only
```

Use the verified checkpoint from the project distribution. PyTorch deserializes this checkpoint with its metadata, which requires a trusted file.

