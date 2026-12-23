# Model Parameters

This directory stores the frozen PyTorch checkpoint used throughout the paper:

- **Filename:** `gennie_trappist1_prism_v1.pt`
- **Size:** `108,711,734` bytes (`103.68 MB`)
- **SHA-256:** `231703a22ee4c7c550cc0098f18b84ef414f91f88fa31a5ffff87155ffb12eee`
- **Architecture:** `GENNIENet` (`27,154,571` parameters, `130` state tensors, `d_model = 768`, `nhead = 6`, 2 spectral layers, 2 bounded-cosine visit layers)
- **Training checkpoint:** `best_epoch = 25`, `u_sig_mode = "log"`

## Why the file is not inside Git

GitHub rejects regular Git objects larger than `100 MB`. To preserve the exact frozen `float32` weights without quantization or re-saving, `*.pt` is excluded via `.gitignore` and distributed as:

1. **GitHub Release Asset (`v1.0.0`):** `https://github.com/D4san/GENNIE/releases/download/v1.0.0/gennie_trappist1_prism_v1.pt`
2. **Zenodo Permanent Archive:** `https://doi.org/10.5281/zenodo.XXXXXXX` (placeholder until DOI reservation is finalized)

## Download and Verify

From the repository root, run:

```bash
python scripts/download_weights.py
```

The script downloads the checkpoint to `model-parameters/gennie_trappist1_prism_v1.pt`, validates its exact byte size and SHA-256 hash, and exits with a non-zero code on any mismatch.

To verify an already downloaded file:

```bash
python scripts/download_weights.py --verify-only
```
