#!/usr/bin/env bash
# Reproduces the main HTS-Former results (five-fold cross-validation on CPC and TCGA-PRAD).
# Outputs (per-fold checkpoints, predictions, split_manifest.csv, config_used.yaml) are written to ./results/pam50/<title>/
set -e
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/hts_former_cpc.yaml
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config configs/hts_former_tcga.yaml
