"""Stage 1: train the RetCCL-initialized instance classifier for one fold.

Only the training patients of the fold are used for gradient updates, and only its checkpoint-selection
patients are used for early stopping and checkpoint selection.

Usage:
    python stage1_train.py --tile_root tiles/CPC --split_file splits/cpc.csv --fold 0 \
        --retccl_ckpt weights/retccl_best_ckpt.pth --out_dir checkpoints/stage1/cpc

Settings (README, Stage 1 table): torchvision ResNet50 with a three-class output layer initialized from
RetCCL, 512 x 512 tiles resized to 224 x 224 with random flips, each tile inheriting the PAM50 label of
its slide, at most 2,000 tiles sampled once per slide, Adam (lr 2e-4), batch size 256, cross-entropy,
at most 200 epochs with early stopping (patience 10) on the slide-level macro-AUC of the
checkpoint-selection set, where the slide-level prediction is the mean of the tile probabilities.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from stage1_common import (TileDataset, build_resnet50, eval_transform, list_tiles, read_split,
                           sample_tiles, train_transform)
from utils import seed_torch


def make_items(slides, tile_root, max_tiles, rng, order):
    items = []
    for s_idx, (sid, label) in enumerate(slides):
        for path in sample_tiles(list_tiles(tile_root, sid, order), max_tiles, rng):
            items.append((path, int(label), s_idx))
    return items


@torch.no_grad()
def slide_probs(model, loader, n_slides, n_classes, device):
    model.eval()
    sums = torch.zeros(n_slides, n_classes)
    counts = torch.zeros(n_slides)
    for x, _, s_idx in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu()
        sums.index_add_(0, s_idx, p)
        counts.index_add_(0, s_idx, torch.ones(len(s_idx)))
    return (sums / counts.clamp(min=1).unsqueeze(1)).numpy()


def main(a):
    seed_torch(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    split = read_split(a.split_file, a.fold)
    train_slides = split['train']
    val_slides = split['checkpoint_selection']
    test_ids = {sid for sid, _ in split.get('test', [])}
    assert not test_ids & {sid for sid, _ in train_slides + val_slides}, 'test patients in training data'

    rng = np.random.RandomState(a.seed + a.fold)
    train_items = make_items(train_slides, a.tile_root, a.max_tiles, rng, a.order)
    val_items = make_items(val_slides, a.tile_root, a.max_tiles, rng, a.order)
    print('Fold {}: {} training slides ({} tiles), {} checkpoint-selection slides ({} tiles)'.format(
        a.fold, len(train_slides), len(train_items), len(val_slides), len(val_items)))

    g = torch.Generator().manual_seed(a.seed + a.fold)
    train_loader = DataLoader(TileDataset(train_items, train_transform(a.input_size)), batch_size=a.batch_size,
                              shuffle=True, num_workers=a.num_workers, generator=g, drop_last=False)
    val_loader = DataLoader(TileDataset(val_items, eval_transform(a.input_size)), batch_size=a.batch_size,
                            shuffle=False, num_workers=a.num_workers)
    val_labels = np.array([label for _, label in val_slides])

    model = build_resnet50(a.n_classes, a.retccl_ckpt).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(a.out_dir, exist_ok=True)
    ckpt_path = os.path.join(a.out_dir, 'fold{}.pt'.format(a.fold))
    best_auc, best_epoch, wait, log = -1., -1, 0, []
    for epoch in range(a.max_epochs):
        model.train()
        total, n = 0., 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        probs = slide_probs(model, val_loader, len(val_slides), a.n_classes, device)
        val_auc = roc_auc_score(val_labels, probs, multi_class='ovr', average='macro', labels=list(range(a.n_classes)))
        log.append({'epoch': epoch, 'train_loss': total / max(n, 1), 'val_macro_auc': val_auc})
        print('epoch {:3d}  loss {:.4f}  checkpoint-selection macro-AUC {:.4f}'.format(epoch, total / max(n, 1), val_auc))
        if val_auc > best_auc:
            best_auc, best_epoch, wait = val_auc, epoch, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_macro_auc': val_auc,
                        'fold': a.fold, 'args': vars(a)}, ckpt_path)
        else:
            wait += 1
            if wait >= a.patience:
                print('Early stopping at epoch {}'.format(epoch))
                break

    pd.DataFrame(log).to_csv(os.path.join(a.out_dir, 'fold{}_log.csv'.format(a.fold)), index=False)
    with open(os.path.join(a.out_dir, 'fold{}_summary.json'.format(a.fold)), 'w') as f:
        json.dump({'fold': a.fold, 'best_epoch': best_epoch, 'best_val_macro_auc': best_auc,
                   'n_train_slides': len(train_slides), 'n_val_slides': len(val_slides)}, f, indent=2)
    print('Selected epoch {} (checkpoint-selection macro-AUC {:.4f}) -> {}'.format(best_epoch, best_auc, ckpt_path))

    if a.predict_test and test_ids:
        # Instance-classifier-only prediction of the test fold (slide = mean tile probability)
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu')['model'])
        test_slides = split['test']
        test_items = make_items(test_slides, a.tile_root, a.max_tiles, np.random.RandomState(a.seed + 100 + a.fold), a.order)
        test_loader = DataLoader(TileDataset(test_items, eval_transform(a.input_size)), batch_size=a.batch_size,
                                 shuffle=False, num_workers=a.num_workers)
        probs = slide_probs(model, test_loader, len(test_slides), a.n_classes, device)
        out = pd.DataFrame({'Fold': a.fold, 'Name': [s for s, _ in test_slides],
                            'True Label': [l for _, l in test_slides], 'Prediction': probs.argmax(1)})
        for c in range(a.n_classes):
            out['Probability Class {}'.format(c)] = probs[:, c]
        out.to_csv(os.path.join(a.out_dir, 'fold{}_test_instance_classifier.csv'.format(a.fold)), index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Stage 1 instance classifier, one fold')
    ap.add_argument('--tile_root', required=True, help='Folder with one subfolder of tiles per slide')
    ap.add_argument('--split_file', required=True, help='Split manifest shared with Stage 2 (export_splits.py)')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--retccl_ckpt', default='', help='RetCCL weights (best_ckpt.pth from the RetCCL release)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_classes', type=int, default=3)
    ap.add_argument('--max_tiles', type=int, default=2000)
    ap.add_argument('--order', default='raster', choices=['raster', 'name'])
    ap.add_argument('--input_size', type=int, default=224)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight_decay', type=float, default=0.)
    ap.add_argument('--max_epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--predict_test', action='store_true', help='Also save instance-classifier predictions of the test fold')
    main(ap.parse_args())
