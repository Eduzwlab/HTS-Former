#!/usr/bin/env bash
# Complete two-stage pipeline for one cohort, fold by fold.
#   bash scripts/pipeline.sh <cohort: cpc|tcga> <tile_root> <feature_root> <retccl_ckpt>
# Example:
#   bash scripts/pipeline.sh cpc tiles/CPC features/CPC weights/retccl_best_ckpt.pth
set -e
COHORT=$1; TILES=$2; FEATS=$3; RETCCL=$4
SPLIT=splits/${COHORT}.csv
CKPT=checkpoints/stage1/${COHORT}

# 0. patient-level split shared by both stages
python export_splits.py --label_csv ${FEATS}/label.csv --out ${SPLIT}

for k in 0 1 2 3 4; do
  # 1. Stage 1: instance classifier of fold k (training patients of fold k only)
  python stage1_train.py --tile_root ${TILES} --split_file ${SPLIT} --fold ${k} \
      --retccl_ckpt ${RETCCL} --out_dir ${CKPT} --predict_test
  # 2. features of all patients with the encoder of fold k -> ${FEATS}/fold${k}/pt
  python extract_features.py --tile_root ${TILES} --label_csv ${FEATS}/label.csv \
      --encoder ${CKPT}/fold${k}.pt --fold ${k} --out_root ${FEATS}
done

# 3. Stage 2: bag classifier of each fold on the features of the same fold
python main.py --config configs/hts_former_${COHORT}.yaml
python evaluate.py --pred results/pam50/hts_former_${COHORT}/TEST_RESULT_PATIENT_BASED_FINAL.csv \
    --out results/pam50/hts_former_${COHORT}/metrics.json
