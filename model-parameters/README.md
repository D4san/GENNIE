# Model Parameters

This directory stores the frozen PyTorch checkpoint used throughout the paper:

- **Filename:** `gennie_trappist1_prism_v1.pt`
- **Size:** `108,711,734` bytes (`103.68 MiB`)
- **SHA-256:** `231703a22ee4c7c550cc0098f18b84ef414f91f88fa31a5ffff87155ffb12eee`
- **Architecture:** `GENNIENet` (`27,154,571` parameters, `130` state tensors, `d_model = 768`, `nhead = 6`, 2 spectral layers, 2 bounded-cosine visit layers)
- **Training checkpoint:** `best_epoch = 25`, `u_sig_mode = "log"`

## Get the checkpoint

The complete GENNIE archive includes the checkpoint in this directory. Git checkouts obtain it separately because its size exceeds GitHub's 100 MiB per-file limit. Once the `v1.0.0` GitHub release asset is available, run this from the checkout root:

```bash
python scripts/download_weights.py
```

If you already have the archive, copy its checkpoint into this directory. Verify either copy from the repository root:

```bash
python scripts/download_weights.py --verify-only
```

Use the verified checkpoint from the project distribution. PyTorch deserializes this checkpoint with its metadata, which requires a trusted file.
