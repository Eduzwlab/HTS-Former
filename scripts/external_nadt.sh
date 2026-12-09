#!/usr/bin/env bash
# Locked NADT-PRAD inference with the released TCGA-PRAD fold-3 model (no retraining).
#   bash scripts/external_nadt.sh <nadt_tile_root> <nadt_feature_root>
# The two checkpoints are expected in checkpoints/ (see README, Released model).
set -e
TILES=$1; FEATS=$2
python extract_features.py --tile_root ${TILES} --label_csv ${FEATS}/label.csv \
    --encoder checkpoints/tcga_fold3_instance_encoder.pt --fold 3 --out_root ${FEATS}
python infer_external.py --config configs/hts_former_tcga.yaml --folds 3 \
    --bag_ckpt checkpoints/tcga_fold3_bag_classifier.pt \
    --feature_root ${FEATS} --label_csv ${FEATS}/label.csv --out_dir results/nadt
python evaluate.py --pred results/nadt/fold3.csv --n_boot 1000 --out results/nadt/metrics_fold3.json
