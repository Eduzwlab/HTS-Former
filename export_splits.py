"""Export the patient-level five-fold split as a manifest shared by Stage 1 and Stage 2.

The split is generated with exactly the same sequence of random calls as main.py
(seed_torch -> shuffle of label.csv rows -> get_kflod), so for the same label.csv and seed it
reproduces the split of the reported experiments.

Usage:
    python export_splits.py --label_csv features/CPC/label.csv --out splits/cpc.csv
    python export_splits.py --label_csv features/TCGA-PRAD/label.csv --out splits/tcga.csv

    # optional: check the exported split against the manifest written by an earlier run
    python export_splits.py --label_csv features/CPC/label.csv --out splits/cpc.csv \
        --check results/pam50/hts_former_cpc/split_manifest.csv
"""
import argparse
import os
import random

import pandas as pd

from dataloader import get_patient_label, get_kflod
from utils import seed_torch


def export(label_csv, seed=1, cv_fold=5, val_ratio=0.1):
    seed_torch(seed)
    p, l = get_patient_label(label_csv)
    index = list(range(len(p)))
    random.shuffle(index)
    p, l = p[index], l[index]
    tr_p, tr_l, te_p, te_l, va_p, va_l = get_kflod(cv_fold, p, l, val_ratio)
    rows = []
    for k in range(cv_fold):
        for role, ps, ls in (('train', tr_p[k], tr_l[k]),
                             ('checkpoint_selection', va_p[k], va_l[k]),
                             ('test', te_p[k], te_l[k])):
            rows += [(k, str(s), int(y), role) for s, y in zip(ps, ls)]
    return pd.DataFrame(rows, columns=['fold', 'slide_id', 'label', 'set'])


def summarize(df):
    print(df.groupby(['fold', 'set', 'label']).size().unstack('label', fill_value=0).to_string())
    for k, f in df.groupby('fold'):
        test = set(f.loc[f['set'] == 'test', 'slide_id'])
        other = set(f.loc[f['set'] != 'test', 'slide_id'])
        assert not test & other, 'fold {}: test patients overlap the training data'.format(k)
    assert df[df['set'] == 'test']['slide_id'].is_unique, 'a patient is in more than one test fold'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--label_csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cv_fold', type=int, default=5)
    ap.add_argument('--val_ratio', type=float, default=0.1)
    ap.add_argument('--check', default='', help='Earlier split_manifest.csv to compare with')
    a = ap.parse_args()

    df = export(a.label_csv, a.seed, a.cv_fold, a.val_ratio)
    summarize(df)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print('Saved {} rows to {}'.format(len(df), a.out))

    if a.check:
        ref = pd.read_csv(a.check, dtype={'slide_id': str})
        key = ['fold', 'slide_id', 'set']
        same = (df[key].reset_index(drop=True).equals(ref[key].reset_index(drop=True)))
        print('Identical to {} (including row order): {}'.format(a.check, same))
        if not same:
            m = df.merge(ref, on=['fold', 'slide_id'], how='outer', suffixes=('', '_ref'), indicator=True)
            diff = m[(m['_merge'] != 'both') | (m['set'] != m['set_ref'])]
            print('{} rows differ:'.format(len(diff)))
            print(diff.head(20).to_string())
