#!/usr/bin/env bash
# Runs every bag-level experiment that has a configuration file in configs/
# (requires the fold-specific features and split manifests; see scripts/pipeline.sh)
set -e
for cfg in configs/*.yaml; do
  echo "=== ${cfg} ==="
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py --config "${cfg}"
done
