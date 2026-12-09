# Mamba (vendored)

This folder contains the Mamba selective state-space model used by the MambaMIL baseline,
adapted from the official repository (https://github.com/state-spaces/mamba) with the
bidirectional (BiMamba) and sequence-reordering (SRMamba) variants of MambaMIL
(https://github.com/isyangshu/MambaMIL). Only the files needed to build and run the model are kept.
See LICENSE for the license of the original code.

Build the CUDA extensions with `pip install -e .` in this folder.
