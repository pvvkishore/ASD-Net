# Experimental training variants

This folder holds intermediate iterations of the ASD-Net training pipeline,
preserved for transparency. None of these scripts produced the numbers
reported in the manuscript.

- `train_jed_v2.py` — early temporal head, no adversary
- `train_jed_v3.py` — added GRL branch, single inner-loop adversary update
- `train_jed_strong.py` — strong-adversary inner loop, no periodic re-init

The canonical script is `../train_jed_signer.py` (root), which adds periodic
adversary re-initialization and produces the 86.3% LOSO Top-1 reported in
Table 2 of the manuscript.
