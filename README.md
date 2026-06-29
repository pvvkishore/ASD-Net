# ASD-Net: Adversarial Signer Disentanglement for Word-Level Indian Sign Language Recognition

Official implementation of **ASD-Net**, a parameter-efficient, signer-invariant word-level Indian Sign Language (ISL) recognizer built on a frozen DINOv2 vision encoder with an adversarial signer-disentanglement branch (manuscript under review).

## Method summary

ASD-Net pairs a frozen self-supervised image encoder (DINOv2 ViT-S/14 with 4 registers) with a lightweight temporal transformer head (~1.2M trainable parameters) and an adversarial branch that suppresses signer identity during training via gradient reversal. The adversary is discarded at inference. The recognizer is RGB-only and requires no pose stream, multi-modal fusion, or signer/illumination labels at test time.

## Headline results (WLISL-SIL, 5-fold leave-one-signer-out)

| Configuration | Top-1 (mean ± std) | Best-epoch | Signer probe ↓ |
|---|---|---|---|
| From-scratch backbone | 14.5 ± 1.9 | — | — |
| Frozen baseline (no disentanglement) | 85.4 ± 6.7 | 90.0 | 56.6 ± 4.7 |
| **ASD-Net (signer-disentangled)** | **86.3 ± 4.5** | **91.5** | **20.1 ± 4.4** |

Signer probe collapses from 56.6% to 20.1% (chance = 20% for 5 signers); paired t-test p ~ 5.6e-5, Cohen's d ~ -8.03. The +0.9-point accuracy difference is within run-to-run variance (p ~ 0.44, not significant); the contribution is signer-invariance achieved at no recognition cost, with a 33% reduction in cross-signer variance (sigma 6.7 -> 4.5).

Cross-corpus generalization (RGB-only, same temporal head): WLASL100 76.4%, INCLUDE-50 73.9%.

## Repository layout

    ASD-Net/
    |-- train.py                    # Frozen baseline training (no disentanglement)
    |-- train_jed_signer.py         # ASD-Net training (signer-disentangled, canonical)
    |-- model.py                    # Temporal head architecture
    |-- model_jed.py                # Temporal head + signer-adversary branch
    |-- dataset.py                  # WLISL-SIL data loader
    |-- extract_features.py         # Cache DINOv2 features (one-time)
    |-- probe.py                    # Linear signer-decodability probe
    |-- consolidate.py              # Aggregate per-fold results and statistics
    |-- make_figures.py             # Regenerate Section 4 figures
    |-- experimental/               # Earlier training iterations (not used for paper)
    |-- requirements.txt
    |-- LICENSE
    |-- README.md

## Environment

Tested on Ubuntu 24.04, Python 3.10+, CUDA 12.2, NVIDIA Quadro RTX 4000 (8GB VRAM).

Setup:

    git clone https://github.com/pvvkishore/ASD-Net.git
    cd ASD-Net
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt

## Data and pretrained artifacts

The WLISL-SIL dataset and cached DINOv2 features are not included in this repository (size: ~7 GB clips + ~5 MB features + ~113 MB checkpoints). They will be hosted on Zenodo with a DOI.

**TODO before final submission:** upload WLISL-SIL + cached features + checkpoints to Zenodo, replace the line below with the DOI.

> Zenodo DOI: *To be added.*

Until then, the data layout expected by `dataset.py` is documented in that file's header.

## Reproducing the manuscript numbers

After placing the dataset under `data/WLISL-SIL/`:

    # 1. Cache DINOv2 features (one-time, ~10 min on Quadro RTX 4000)
    python extract_features.py

    # 2. Train frozen baseline (5 LOSO folds)
    python train.py

    # 3. Train ASD-Net (5 LOSO folds, with GRL signer adversary)
    python train_jed_signer.py

    # 4. Run linear signer probe on both representations
    python probe.py

    # 5. Aggregate per-fold results and run paired significance tests
    python consolidate.py

    # 6. Regenerate Section 4 figures
    python make_figures.py

Per-fold results in `results_consolidated.json` are reported in Tables 2, 5, and 6 of the manuscript. In the `per_fold` block, group `baseline` corresponds to the frozen baseline and group `jed` corresponds to ASD-Net (signer-disentangled).

## Citation

Manuscript currently under review. Please cite this repository in the interim:

    @misc{kishore2026asdnet,
      title  = {ASD-Net: Adversarial Signer Disentanglement for Word-Level Indian Sign Language Recognition},
      author = {Kishore, P. V. V.},
      year   = {2026},
      note   = {Manuscript under review},
      url    = {https://github.com/pvvkishore/ASD-Net}
    }

Citation will be updated once the paper is accepted.

## License

MIT — see LICENSE.

## Acknowledgments

- DINOv2 features from facebookresearch/dinov2 (https://github.com/facebookresearch/dinov2).
- WLASL100 and INCLUDE-50 used as cross-corpus benchmarks (see manuscript references).
- Compute support from KL University (KLEF) Biomechanics & Vision Computing Research Center.
