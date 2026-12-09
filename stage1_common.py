"""Shared helpers for Stage 1 (instance classifier) training and fold-specific feature extraction.

Tiles are read from <tile_root>/<slide_id>/*.{jpg,jpeg,png,tif}, as produced by the KatherLab
preProcessing pipeline after Macenko normalization.
"""
import glob
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXT = ('*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff')
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_COORD = re.compile(r'\((\d+),\s*(\d+)\)')


def tile_coords(path):
    """(x, y) parsed from a tile name such as <slide>_(x,y).jpg, or None."""
    m = _COORD.search(os.path.basename(path))
    return (int(m.group(1)), int(m.group(2))) if m else None


def list_tiles(tile_root, slide_id, order='raster'):
    """All tiles of a slide. order='raster' sorts by (y, x) parsed from the file name, which gives the
    raster-scan order used by the CATA grid; order='name' sorts by file name."""
    files = []
    for ext in IMG_EXT:
        files += glob.glob(os.path.join(tile_root, str(slide_id), ext))
    if not files:
        raise FileNotFoundError('No tiles found for slide {} in {}'.format(slide_id, tile_root))
    if order == 'raster':
        coords = [tile_coords(f) for f in files]
        if any(c is None for c in coords):
            raise ValueError('Tile coordinates could not be parsed for slide {}; use --order name'.format(slide_id))
        files = [f for _, f in sorted(zip(coords, files), key=lambda t: (t[0][1], t[0][0], t[1]))]
    else:
        files = sorted(files)
    return files


def sample_tiles(files, max_tiles, rng):
    """Up to max_tiles tiles drawn once without replacement (all tiles if fewer)."""
    if len(files) <= max_tiles:
        return list(files)
    idx = np.sort(rng.choice(len(files), size=max_tiles, replace=False))
    return [files[i] for i in idx]


def train_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class TileDataset(Dataset):
    """Tiles with the slide label and the slide index (used to average tile probabilities per slide)."""

    def __init__(self, items, transform):
        self.items = items  # list of (path, label, slide_index)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, slide_idx = self.items[i]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label, slide_idx


def build_resnet50(n_classes=3, retccl_ckpt=''):
    """torchvision ResNet50 with a three-class output layer, all other weights from RetCCL."""
    model = torchvision.models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    if retccl_ckpt:
        state = torch.load(retccl_ckpt, map_location='cpu')
        state = state.get('state_dict', state.get('model', state)) if isinstance(state, dict) else state
        state = {k.replace('module.', '').replace('encoder_q.', ''): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith('fc.')}
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if not m.startswith('fc.')]
        if missing:
            raise RuntimeError('RetCCL weights do not cover the backbone: {} missing keys, e.g. {}'.format(len(missing), missing[:5]))
        print('Loaded RetCCL weights from {} ({} unexpected keys ignored)'.format(retccl_ckpt, len(unexpected)))
    return model


class Layer3Features(nn.Module):
    """Output of ResNet50 layer3 after global average pooling (1024-dimensional)."""

    def __init__(self, resnet):
        super().__init__()
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                                  resnet.layer1, resnet.layer2, resnet.layer3)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return torch.flatten(self.pool(self.stem(x)), 1)


def read_split(split_file, fold):
    import pandas as pd
    sp = pd.read_csv(split_file, dtype={'slide_id': str})
    f = sp[sp['fold'] == fold]
    if len(f) == 0:
        raise ValueError('Fold {} is missing from {}'.format(fold, split_file))
    return {role: list(zip(g['slide_id'], g['label'].astype(int))) for role, g in f.groupby('set')}
