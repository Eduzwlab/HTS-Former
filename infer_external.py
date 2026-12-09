"""Locked inference on an external cohort (NADT-PRAD) without retraining.

Each bag classifier is applied to the features extracted by the instance encoder of the same fold
(<feature_root>/fold<k>/pt). The script writes the patient-level predictions of every fold model and,
when more than one fold is given, of their probability-averaged ensemble.

Released model (TCGA-PRAD fold 3):
    python extract_features.py --tile_root tiles/NADT --label_csv features/NADT/label.csv \
        --encoder checkpoints/tcga_fold3_instance_encoder.pt --fold 3 --out_root features/NADT
    python infer_external.py --config configs/hts_former_tcga.yaml --folds 3 \
        --bag_ckpt checkpoints/tcga_fold3_bag_classifier.pt \
        --feature_root features/NADT --label_csv features/NADT/label.csv --out_dir results/nadt
    python evaluate.py --pred results/nadt/fold3.csv

Models of a cross-validation run (bag classifiers <run_dir>/fold_<k>_model_best_auc.pt):
    python infer_external.py --run_dir results/pam50/hts_former_tcga --folds 0 1 2 3 4 \
        --feature_root features/NADT --label_csv features/NADT/label.csv --out_dir results/nadt
"""
import argparse
import os
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

import main as hts
from dataloader import WSIFeatureDataset, get_patient_label

# defaults of options that configuration files may leave out
DEFAULTS = {'cata_mode': 'replicate', 'cc_softmax': 'query', 'coord_step': 512, 'h5_dir': '',
            'sort_by_coords': False, 'eval_shuffle': False, 'group_shuffle': False, 'patch_shuffle': False,
            'fold_features': True, 'seed': 1}


def parser_defaults():
    """Default values of all arguments of main.py."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main.py')).read()
    start = src.index("    parser = argparse.ArgumentParser")
    end = src.index("    args = parser.parse_args()")
    ns = {}
    exec("import argparse, os, yaml\n" + "\n".join(l[4:] for l in src[start:end].splitlines()), ns)
    return vars(ns['parser'].parse_args([]))


def load_args(a):
    cfg = parser_defaults()
    if a.run_dir:
        with open(os.path.join(a.run_dir, 'config_used.yaml')) as f:
            cfg.update(yaml.safe_load(f))
    else:
        with open(a.config) as f:
            cfg.update(yaml.safe_load(f))
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, v)
    args = Namespace(**cfg)
    args.no_log = True
    if args.cata_mode == 'coord' or args.sort_by_coords:
        args.h5_dir = a.h5_dir or os.path.join(a.feature_root, 'h5')
    return args


def bag_checkpoint(a, k, i):
    if a.bag_ckpt:
        return a.bag_ckpt[i]
    return os.path.join(a.run_dir, 'fold_{}_model_best_auc.pt'.format(k))


def predict_fold(args, a, k, i, slides, labels, device):
    feat_root = os.path.join(a.feature_root, 'fold{}'.format(k))
    if not os.path.isdir(os.path.join(feat_root, 'pt')):
        raise FileNotFoundError('{} not found: extract the external features with the instance encoder of fold {}'.format(feat_root, k))
    model, _ = hts.build_model(args, device)
    ckpt_path = bag_checkpoint(a, k, i)
    hts.load_bag_state_dict(model, torch.load(ckpt_path, map_location='cpu'))
    print('fold {}: loaded {}'.format(k, ckpt_path))
    loader = DataLoader(WSIFeatureDataset(slides, labels, feat_root), batch_size=1, shuffle=False, num_workers=0)
    out = hts.test_final(args, model, loader, device, nn.CrossEntropyLoss())
    bag_labels, bag_predictions, file_name = out[-4], out[-3], out[-2]
    P = np.array(bag_predictions, dtype=float)
    df = pd.DataFrame({'fold': k, 'Name': [str(n) for n in file_name], 'True Label': np.array(bag_labels, dtype=int),
                       'Prediction': P.argmax(1)})
    for c in range(P.shape[1]):
        df['Probability Class {}'.format(c)] = P[:, c]
    return df


def main(a):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = load_args(a)
    slides, labels = get_patient_label(a.label_csv)
    os.makedirs(a.out_dir, exist_ok=True)

    per_fold = [predict_fold(args, a, k, i, slides, labels, device) for i, k in enumerate(a.folds)]
    for df in per_fold:
        df.to_csv(os.path.join(a.out_dir, 'fold{}.csv'.format(int(df['fold'].iloc[0]))), index=False)

    if len(per_fold) > 1:
        pcols = [c for c in per_fold[0].columns if c.startswith('Probability Class')]
        ens = per_fold[0][['Name', 'True Label']].copy()
        for df in per_fold[1:]:
            assert (df['Name'].values == ens['Name'].values).all()
        ens[pcols] = np.mean([df[pcols].values for df in per_fold], axis=0)
        ens.insert(2, 'Prediction', ens[pcols].values.argmax(1))
        ens.to_csv(os.path.join(a.out_dir, 'ensemble.csv'), index=False)
    print('Saved the predictions of folds {} to {}'.format(a.folds, a.out_dir))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Locked external inference with fold-specific instance encoders and bag classifiers')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--run_dir', help='Output folder of a cross-validation run (config_used.yaml, fold_<k>_model_best_auc.pt)')
    src.add_argument('--config', help='Configuration file of the model (e.g. configs/hts_former_tcga.yaml), used with --bag_ckpt')
    ap.add_argument('--bag_ckpt', nargs='+', default=[], help='Bag-classifier checkpoints, one per fold in --folds (with --config)')
    ap.add_argument('--feature_root', required=True, help='External features, one subfolder fold<k>/pt per instance encoder')
    ap.add_argument('--label_csv', required=True)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--h5_dir', default='', help='Tile coordinates, only for cata_mode=coord or sort_by_coords')
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args()
    if a.config and len(a.bag_ckpt) != len(a.folds):
        ap.error('--config requires one --bag_ckpt per fold in --folds')
    main(a)
