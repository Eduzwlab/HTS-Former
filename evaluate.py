"""Reproducible one-vs-rest macro-AUC evaluation.
Fold SD uses ddof=1. Fold-mean CI resamples rows within each fold and true class;
the fixed five fold AUCs are averaged on every bootstrap replicate.
External CI resamples rows within each true class. Percentile 95% intervals.
These intervals condition on the trained models and fixed data partitions;
they do not include model-retraining variability. One row must represent one
independent patient; repeated patient slides require patient-level handling.
"""
# Dependencies: numpy pandas scikit-learn; python-docx only for --supplement.
# Example:
# python evaluate.py --pred CPC.csv TCGA.csv NADT.csv --output_dir results
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score)

CLASS_NAMES = ['Basal', 'LumA', 'LumB']




def point_metrics(y, P):
    n_classes = P.shape[1]
    yhat = P.argmax(1)
    labels = list(range(n_classes))
    out = {
        'macro_auc': roc_auc_score(y, P, multi_class='ovr', average='macro', labels=labels),
        'balanced_accuracy': balanced_accuracy_score(y, yhat),
        'macro_f1': f1_score(y, yhat, average='macro', labels=labels, zero_division=0),
        'accuracy': float(np.mean(yhat == y)),
    }
    for c in labels:
        pos = y == c
        name = CLASS_NAMES[c] if n_classes == len(CLASS_NAMES) else str(c)
        out['auc_' + name] = roc_auc_score(pos.astype(int), P[:, c]) if 0 < pos.sum() < len(y) else float('nan')
        out['sensitivity_' + name] = '{}/{}'.format(int(((yhat == c) & pos).sum()), int(pos.sum()))
        out['n_predicted_' + name] = int((yhat == c).sum())
    return out


def stratified_indices(y, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], size=(y == c).sum(), replace=True) for c in np.unique(y)])




def fold_mean_auc(df, pcols):
    if 'Fold' not in df.columns:
        return None
    aucs = []
    for _, f in df.groupby('Fold'):
        aucs.append(roc_auc_score(f['True Label'].values, f[pcols].values, multi_class='ovr', average='macro',
                                  labels=list(range(len(pcols)))))
    return {'fold_aucs': [float(a) for a in aucs], 'mean': float(np.mean(aucs)), 'sd': float(np.std(aucs, ddof=1))}







def fold_bootstrap(df, pcols, n_boot=1000, seed=1):
    rng = np.random.RandomState(seed)
    groups = [(f['True Label'].to_numpy(dtype=int), f[pcols].to_numpy(dtype=float))
              for _, f in df.groupby('Fold', sort=True)]
    samples = []
    for _ in range(n_boot):
        aucs = []
        for y, P in groups:
            idx = stratified_indices(y, rng)
            aucs.append(roc_auc_score(y[idx], P[idx], multi_class='ovr',
                                     average='macro', labels=list(range(len(pcols)))))
        samples.append(float(np.mean(aucs)))
    return [float(v) for v in np.percentile(samples, [2.5, 97.5])], samples



def load_predictions(path):
    df = pd.read_csv(path)
    if 'slide_id' in df and 'Name' not in df:
        df = df.rename(columns={'slide_id': 'Name', 'true_cls': 'True Label'})
    # Accept per-class probability columns named raw_<Class> or Probability_<Class>
    # (e.g. NADT: Probability_Basal, Probability_LumA, Probability_LumB).
    for prefix in ['raw_', 'Probability_']:
        alias = {prefix+n: 'Probability Class '+str(i) for i, n in enumerate(CLASS_NAMES)}
        if all(a in df for a in alias) and not any(v in df for v in alias.values()):
            df = df.rename(columns=alias)
            break
    cols = ['Probability Class '+str(i) for i in range(3)]
    required = ['Name', 'True Label'] + cols
    if any(c not in df for c in required):
        raise ValueError('Missing columns: '+str([c for c in required if c not in df]))
    if df[required].isna().any().any() or df['Name'].astype(str).duplicated().any():
        raise ValueError('Missing values or duplicate sample IDs; verify patient independence')
    if not df['True Label'].isin([0,1,2]).all():
        raise ValueError('True Label must be 0=Basal, 1=LumA, 2=LumB')
    y = df['True Label'].to_numpy(dtype=int)
    P = df[cols].to_numpy(dtype=float)
    if set(y) != {0,1,2}:
        raise ValueError('All three reference classes are required')
    if not np.isfinite(P).all() or (P < 0).any() or (P > 1).any() or not np.allclose(P.sum(1),1):
        raise ValueError('Probabilities must be finite, in [0,1], and sum to 1; no normalization is applied')
    for c in ['Prediction', 'pred_cls_raw']:
        if c in df and not np.array_equal(df[c].to_numpy(), P.argmax(1)):
            raise ValueError(c+' disagrees with probability argmax')
    if 'Fold' in df:
        if df['Fold'].isna().any():
            raise ValueError('Missing Fold values')
        for fold,f in df.groupby('Fold'):
            if set(f['True Label']) != {0,1,2}:
                raise ValueError('Fold '+str(fold)+' lacks a reference class')
    return df, cols, y, P


def pooled_auc_intervals(y, P, n_boot, seed):
    # One shared patient resample for all class AUCs in each replicate.
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_boot):
        ix = stratified_indices(y,rng)
        aucs = [roc_auc_score(y[ix] == c,P[ix,c]) for c in range(3)]
        samples.append([np.mean(aucs)] + aucs)
    samples = np.asarray(samples)
    return np.percentile(samples,[2.5,97.5],axis=0).T.tolist(), samples


def evaluate(path, estimator, n_boot, seed):
    import hashlib, platform, sklearn
    from pathlib import Path
    df,cols,y,P = load_predictions(path)
    if estimator == 'auto':
        estimator = 'fold-mean' if 'Fold' in df else 'pooled'
    if estimator == 'fold-mean' and 'Fold' not in df:
        raise ValueError('Fold column required. Lowercase fold in external files is model metadata, not CV partitions.')
    cm = confusion_matrix(y,P.argmax(1),labels=[0,1,2])
    ci,pooled_samples = pooled_auc_intervals(y,P,n_boot,seed)
    point = point_metrics(y,P)
    rows = []
    for c,name in enumerate(CLASS_NAMES):
        tp = int(cm[c,c]); fn = int(cm[c].sum()-tp); fp = int(cm[:,c].sum()-tp)
        tn = int(cm.sum()-tp-fn-fp)
        rows.append(dict(subtype=name,n=int(cm[c].sum()),
            Basal=int(cm[c,0]),LumA=int(cm[c,1]),LumB=int(cm[c,2]),
            auc=point['auc_'+name],auc_ci_low=ci[c+1][0],auc_ci_high=ci[c+1][1],
            sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
            precision=tp/(tp+fp) if tp+fp else 0.,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            n_predicted=int(cm[:,c].sum()),tp=tp,fn=fn,fp=fp,tn=tn))
    res = dict(file=str(path),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        n_rows=len(df),n_bootstrap=n_boot,seed=seed,estimator=estimator,sd_ddof=1,
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__),
        pooled_point_metrics=point,pooled_macro_auc_ci95=ci[0],class_metrics=rows,
        confusion_matrix=cm.tolist(),predicted_counts=cm.sum(0).tolist(),
        class_mapping=dict(enumerate(CLASS_NAMES)),
        ci_scope='Conditional on fixed models and partitions; excludes model-retraining variability')
    if 'Fold' in df:
        res['fold_mean_auc'] = fold_mean_auc(df,cols)
        res['fold_ids'] = [str(k) for k,_ in df.groupby('Fold',sort=True)]
    if estimator == 'fold-mean':
        res['macro_auc'] = res['fold_mean_auc']['mean']
        res['macro_auc_sd'] = res['fold_mean_auc']['sd']
        res['macro_auc_ci95'], samples = fold_bootstrap(df,cols,n_boot,seed)
        res['ci_method'] = 'percentile; stratified within each fixed fold and true class'
    else:
        res['macro_auc'] = point['macro_auc']; res['macro_auc_ci95'] = ci[0]
        samples = pooled_samples[:,0].tolist()
        res['ci_method'] = 'percentile; patient resampling stratified by true class'
    return res, samples, pooled_samples


def audit_supplement(path, results):
    # Compare displayed table cells, not unrounded numerical equality.
    from docx import Document
    import re
    tables = Document(path).tables
    s2 = [t for t in tables if any('CPC cohort' in c.text for r in t.rows for c in r.cells)]
    s3 = [t for t in tables if 'AUC (95% CI)' in [c.text for c in t.rows[0].cells]]
    if len(s2)!=1 or len(s3)!=1:
        raise ValueError('Cannot uniquely identify Tables S2 and S3')
    parsed = {}
    for table,initial in [(s2[0],None),(s3[0],'NADT')]:
        cohort=initial
        for r in table.rows[1:]:
            cells=[c.text.strip() for c in r.cells]
            if cells[0]=='CPC cohort': cohort='CPC'; continue
            if cells[0]=='TCGA-PRAD cohort': cohort='TCGA'; continue
            if cells[0] in CLASS_NAMES+['Predicted']:
                parsed[(cohort,cells[0])]=cells
    records=[]
    for cohort,res in results.items():
        if cohort not in ['CPC','TCGA','NADT']: continue
        table='S3' if cohort=='NADT' else 'S2'
        for row in res['class_metrics']:
            key=(cohort,row['subtype'])
            if key not in parsed: raise ValueError('Missing supplement row '+str(key))
            cells=parsed[key]
            checks=[('n',1,str(row['n']))]+[(n,i,str(row[n])) for i,n in enumerate(CLASS_NAMES,2)]
            auc=f"{row['auc']:.3f}"
            if cohort=='NADT': auc+=f" ({row['auc_ci_low']:.3f}, {row['auc_ci_high']:.3f})"
            checks += [('auc_ci' if cohort=='NADT' else 'auc',5,auc),
                       ('sensitivity',6,f"{row['sensitivity']:.3f}"),
                       ('specificity',7,f"{row['specificity']:.3f}"),('f1',8,f"{row['f1']:.3f}")]
            for metric,i,value in checks:
                observed=cells[i]
                norm=lambda s: re.findall(r'-?\d+(?:\.\d+)?',s.replace('−','-'))
                records.append(dict(table=table,cohort=cohort,subtype=row['subtype'],metric=metric,
                    supplement=observed,calculated=value,match=norm(observed)==norm(value)))
        cells=parsed[(cohort,'Predicted')]
        for i,value in enumerate([res['n_rows']]+res['predicted_counts'],1):
            records.append(dict(table=table,cohort=cohort,subtype='Predicted',metric=['n','Basal','LumA','LumB'][i-1],
                supplement=cells[i],calculated=str(value),match=cells[i]==str(value)))
    return records


def main(a):
    from pathlib import Path
    if a.n_boot<2: raise ValueError('n_boot must be at least 2')
    if a.out and len(a.pred)!=1: raise ValueError('--out requires a single input; use --output_dir for a batch')
    if a.cohort and len(a.cohort)!=len(a.pred): raise ValueError('Supply one --cohort name per --pred file')
    results={}
    outdir=Path(a.output_dir) if a.output_dir else None
    if outdir: outdir.mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(a.pred):
        cohort=a.cohort[i] if a.cohort else next((c for c in ['TCGA','CPC','NADT'] if c in Path(path).name.upper()),Path(path).stem)
        if cohort in results: raise ValueError('Duplicate cohort name')
        res,samples,pooled_samples=evaluate(path,a.estimator,a.n_boot,a.seed)
        results[cohort]=res
        lo,hi=res['macro_auc_ci95']
        print(f"{cohort}: N={res['n_rows']}; {res['estimator']} macro-AUC={res['macro_auc']:.3f}; 95% CI {lo:.3f}-{hi:.3f}"+
              (f"; SD={res['macro_auc_sd']:.3f}" if 'macro_auc_sd' in res else ''))
        print(pd.DataFrame(res['class_metrics']).to_string(index=False,float_format=lambda v:f'{v:.3f}'))
        target=Path(a.out) if a.out else (outdir/(cohort+'_metrics.json') if outdir else None)
        if target:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(res,indent=2),encoding='utf-8')
            stem=target.with_suffix('')
            pd.DataFrame(res['class_metrics']).to_csv(str(stem)+'_class_metrics.csv',index=False)
            pd.DataFrame({'replicate':np.arange(1,a.n_boot+1),'macro_auc':samples}).to_csv(str(stem)+'_bootstrap.csv',index=False)
            pd.DataFrame(pooled_samples,columns=['macro_auc']+['auc_'+c for c in CLASS_NAMES]).to_csv(str(stem)+'_pooled_bootstrap.csv',index=False)
    if a.supplement:
        audit=pd.DataFrame(audit_supplement(a.supplement,results))
        print(f"Tables S2/S3 audit: {int(audit['match'].sum())}/{len(audit)} cells match at displayed precision")
        print(audit.loc[~audit['match']].to_string(index=False))
        if outdir: audit.to_csv(outdir/'supplement_audit.csv',index=False)
    if outdir:
        pd.DataFrame([dict(cohort=c,n=r['n_rows'],estimator=r['estimator'],macro_auc=r['macro_auc'],
            sd=r.get('macro_auc_sd'),ci_low=r['macro_auc_ci95'][0],ci_high=r['macro_auc_ci95'][1],
            pooled_macro_auc=r['pooled_point_metrics']['macro_auc']) for c,r in results.items()]).to_csv(outdir/'summary.csv',index=False)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pred',required=True,nargs='+')
    ap.add_argument('--cohort',nargs='+',help='Optional cohort names, in input order: CPC TCGA NADT')
    ap.add_argument('--estimator',choices=['auto','fold-mean','pooled'],default='auto')
    ap.add_argument('--n_boot',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--out',default='',help='Single-input JSON output path')
    ap.add_argument('--output_dir',default='',help='Batch output directory')
    ap.add_argument('--supplement',default='',help='Optional DOCX Table S2/S3 audit; requires python-docx')
    main(ap.parse_args())
