"""Fold-specific feature extraction with the Stage 1 encoder of one fold.

The encoder of fold k extracts features for every slide of the cohort (training, checkpoint-selection,
and test patients) and for external cohorts. Test patients are only encoded, never used for training.
Features are written to <out_root>/fold<k>/pt/<slide_id>.pt as tensors of shape [n_tiles, 1024], with the
tiles in raster-scan order, and the tile coordinates to <out_root>/fold<k>/coords/<slide_id>.csv.

Usage:
    # all slides of the cohort
    python extract_features.py --tile_root tiles/CPC --label_csv features/CPC/label.csv \
        --encoder checkpoints/stage1/cpc/fold0.pt --fold 0 --out_root features/CPC
    # external cohort with the released instance encoder of TCGA-PRAD fold 3
    python extract_features.py --tile_root tiles/NADT --label_csv features/NADT/label.csv \
        --encoder checkpoints/tcga_fold3_instance_encoder.pt --fold 3 --out_root features/NADT
    # original RetCCL weights (ablation without Stage 1): one feature set, no fold
    python extract_features.py --tile_root tiles/CPC --label_csv features/CPC/label.csv \
        --retccl_ckpt weights/retccl_best_ckpt.pth --out_root features/CPC_retccl
"""
import argparse
import hashlib
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from stage1_common import Layer3Features, TileDataset, build_resnet50, eval_transform, list_tiles, tile_coords


def main(a):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.encoder:
        resnet = build_resnet50(a.n_classes)
        ckpt = torch.load(a.encoder, map_location='cpu')
        state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        resnet.load_state_dict({k.replace('module.', ''): v for k, v in state.items()})
        if isinstance(ckpt, dict) and 'fold' in ckpt and ckpt['fold'] != a.fold:
            raise ValueError('Encoder {} belongs to fold {}, not fold {}'.format(a.encoder, ckpt['fold'], a.fold))
        out_dir = os.path.join(a.out_root, 'fold{}'.format(a.fold))
    else:
        resnet = build_resnet50(a.n_classes, a.retccl_ckpt)
        out_dir = a.out_root
    model = Layer3Features(resnet).to(device).eval()

    labels = pd.read_csv(a.label_csv, header=None, dtype=str)
    if not labels.iloc[0, 1].strip().isdigit():
        labels = labels.iloc[1:]
    slides = labels.iloc[:, 0].tolist()

    os.makedirs(os.path.join(out_dir, 'pt'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'coords'), exist_ok=True)
    tf = eval_transform(a.input_size)
    log = []
    for sid in slides:
        out_path = os.path.join(out_dir, 'pt', '{}.pt'.format(sid))
        if os.path.exists(out_path) and not a.overwrite:
            continue
        files = list_tiles(a.tile_root, sid, a.order)
        loader = DataLoader(TileDataset([(f, 0, 0) for f in files], tf), batch_size=a.batch_size,
                            shuffle=False, num_workers=a.num_workers)
        feats = []
        with torch.no_grad():
            for x, _, _ in loader:
                feats.append(model(x.to(device)).cpu())
        feats = torch.cat(feats).float()
        torch.save(feats, out_path)
        coords = [tile_coords(f) or (None, None) for f in files]
        pd.DataFrame({'tile': [os.path.basename(f) for f in files],
                      'x': [c[0] for c in coords], 'y': [c[1] for c in coords]}).to_csv(
            os.path.join(out_dir, 'coords', '{}.csv'.format(sid)), index=False)
        log.append({'slide_id': sid, 'n_tiles': feats.shape[0],
                    'sha256': hashlib.sha256(feats.numpy().tobytes()).hexdigest()})
        print('{}: {} tiles'.format(sid, feats.shape[0]))
    if log:
        pd.DataFrame(log).to_csv(os.path.join(out_dir, 'feature_manifest.csv'),
                                 mode='a', index=False,
                                 header=not os.path.exists(os.path.join(out_dir, 'feature_manifest.csv')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Fold-specific feature extraction')
    ap.add_argument('--tile_root', required=True)
    ap.add_argument('--label_csv', required=True, help='Slides to encode (slide_id,label)')
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--encoder', default='', help='Stage 1 checkpoint of one fold (stage1_train.py)')
    ap.add_argument('--fold', type=int, default=None, help='Fold of the encoder; features go to <out_root>/fold<k>')
    ap.add_argument('--retccl_ckpt', default='', help='Use the original RetCCL weights instead of a Stage 1 encoder')
    ap.add_argument('--n_classes', type=int, default=3)
    ap.add_argument('--order', default='raster', choices=['raster', 'name'])
    ap.add_argument('--input_size', type=int, default=224)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    if bool(a.encoder) == bool(a.retccl_ckpt):
        ap.error('Give exactly one of --encoder or --retccl_ckpt')
    if a.encoder and a.fold is None:
        ap.error('--fold is required with --encoder')
    main(a)
