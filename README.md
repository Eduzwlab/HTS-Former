# HTS-Former

## A hybrid two-stage weakly supervised learning framework for molecular subtypes of prostate cancer using histopathological slides

HTS-Former predicts three-class PAM50 molecular subtypes (Basal, LumA, LumB) of prostate cancer from H&E whole-slide images (WSIs).

![HTS-Former](./assets/HTS-Former.png)

## Contents

- [Environment](#environment)
- [Overview of the two-stage pipeline](#overview-of-the-two-stage-pipeline)
- [Data layout](#data-layout)
- [Step-by-step commands](#step-by-step-commands)
- [External cohort (NADT-PRAD)](#external-cohort-nadt-prad)
- [Evaluation](#evaluation)
- [Experiments and configuration files](#experiments-and-configuration-files)
- [CATA options](#cata-options)
- [Outputs](#outputs)
- [Released model](#released-model)
- [Predictions](#predictions)
- [Acknowledgements](#acknowledgements)

## Environment

Tested on Ubuntu 18.04 with NVIDIA GeForce RTX 3090 GPUs, Python 3.8.19, PyTorch 2.2.2, and CUDA 11.8.

```shell
# Option 1: create the environment from the provided file
conda env create -f environment.yml
conda activate hts-former

# Option 2: create it manually
conda create -n hts-former python=3.8.19
conda activate hts-former
conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

CLAM-SB and CLAM-MB use the smooth top-k SVM loss in `modules/topk`, from [smooth-topk](https://github.com/oval-group/smooth-topk) (MIT license, see `modules/topk/LICENSE`) as packaged in MHIM-MIL. MambaMIL requires the CUDA extensions of `modules/mamba` to be built (`cd modules/mamba && pip install -e .`).

## Overview of the two-stage pipeline

Both stages are trained within each fold of a patient-level five-fold cross-validation, on the same patient partitions.

1. **Split.** `export_splits.py` writes one split manifest per cohort (`splits/<cohort>.csv`) that lists the training, checkpoint-selection, and test patients of every fold. Stage 1 and Stage 2 both read this file.
2. **Stage 1 (instance classifier).** For each fold `k`, a ResNet50 initialized with [RetCCL](https://github.com/Xiyue-Wang/RetCCL) is trained as a tile-level classifier on the training patients of fold `k` (`stage1_train.py`). Early stopping and checkpoint selection use only the checkpoint-selection patients of fold `k`. Test patients are not used for training or checkpoint selection.
3. **Fold-specific features.** The encoder of fold `k` extracts tile features for all patients of the cohort (`extract_features.py`) into `features/<cohort>/fold<k>/pt/`. Each cohort therefore has five feature sets, one per fold.
4. **Stage 2 (bag classifier).** The bag classifier of fold `k` is trained and evaluated only on the features of fold `k` (`main.py` with `fold_features: true`).

| Stage 1 setting | Value |
| --- | --- |
| Backbone | torchvision ResNet50 with a three-class output layer; all other weights initialized from RetCCL |
| Input | 512 × 512 tiles at 40× (Macenko-normalized), resized to 224 × 224; random horizontal and vertical flips |
| Tile labels | Each tile inherits the PAM50 label of its slide |
| Tiles per slide | Up to 2,000 tiles sampled once per slide (all tiles for slides with fewer) |
| Optimization | Adam, learning rate 2 × 10⁻⁴, batch size 256, cross-entropy loss, at most 200 epochs with early stopping (patience of 10 epochs) |
| Checkpoint | Highest slide-level macro-AUC on the checkpoint-selection set of the fold (slide-level prediction = mean of the tile probabilities) |
| Features | Output of ResNet50 layer3 after global average pooling (1024-dimensional), tiles in raster-scan order |

## Data layout

WSIs are tiled with the KatherLab [preProcessing](https://github.com/KatherLab/preProcessing) pipeline. Tumor regions are tiled into non-overlapping 512 × 512-pixel tiles at 40× (biopsies available only at 20× are tiled at 256 × 256 pixels and resized to 512 × 512), and all tiles are color-normalized with the Macenko method. Tile file names contain the tile coordinates, for example `<slide_id>_(x,y).jpg`, which are used to arrange the tiles in raster-scan order.

```text
tiles/<COHORT>/<slide_id>/<slide_id>_(x,y).jpg       # input tiles
splits/<cohort>.csv                                  # fold,slide_id,label,set  (set = train | checkpoint_selection | test)
checkpoints/stage1/<cohort>/fold<k>.pt               # instance encoder of fold k
features/<COHORT>/
├── label.csv                                        # slide_id,label  (0 = Basal, 1 = LumA, 2 = LumB); header optional
├── fold0/
│   ├── pt/<slide_id>.pt                             # tensor [n_tiles, 1024] from the encoder of fold 0
│   ├── coords/<slide_id>.csv                        # tile names and coordinates, in the order of the .pt rows
│   └── feature_manifest.csv                         # number of tiles and SHA-256 of each feature file
├── ...
└── fold4/
```

Each patient contributes one WSI, so the patient-level split is also the slide-level split.

## Step-by-step commands

`scripts/pipeline.sh` runs all steps for one cohort. The individual commands are:

```shell
# 0. split shared by both stages (reproduces the split of main.py for the same label.csv and seed)
python export_splits.py --label_csv features/CPC/label.csv --out splits/cpc.csv

# 1-2. Stage 1 and fold-specific feature extraction, for k = 0..4
python stage1_train.py --tile_root tiles/CPC --split_file splits/cpc.csv --fold k \
    --retccl_ckpt weights/retccl_best_ckpt.pth --out_dir checkpoints/stage1/cpc --predict_test
python extract_features.py --tile_root tiles/CPC --label_csv features/CPC/label.csv \
    --encoder checkpoints/stage1/cpc/foldk.pt --fold k --out_root features/CPC

# 3. Stage 2 five-fold cross-validation
python main.py --config configs/hts_former_cpc.yaml
```

`--predict_test` additionally saves the instance-classifier-only predictions of the test fold (`fold<k>_test_instance_classifier.csv`). `export_splits.py --check <split_manifest.csv>` compares the exported split with the manifest written by an earlier run.

## External cohort (NADT-PRAD)

NADT-PRAD is analyzed with the TCGA-PRAD model of fold 3, the fold model with the highest macro-AUC on its held-out test fold, without retraining. Its instance encoder extracts the NADT-PRAD features, which are classified by the bag classifier of the same fold. With the [released model](#released-model), `scripts/external_nadt.sh` runs both steps:

```shell
python extract_features.py --tile_root tiles/NADT --label_csv features/NADT/label.csv \
    --encoder checkpoints/tcga_fold3_instance_encoder.pt --fold 3 --out_root features/NADT
python infer_external.py --config configs/hts_former_tcga.yaml --folds 3 \
    --bag_ckpt checkpoints/tcga_fold3_bag_classifier.pt \
    --feature_root features/NADT --label_csv features/NADT/label.csv --out_dir results/nadt
python evaluate.py --pred results/nadt/fold3.csv --cohort NADT
```

`infer_external.py --run_dir <run> --folds 0 1 2 3 4` applies all fold models of a cross-validation run, each with the features of its own instance encoder, and also writes their probability-averaged ensemble. Applied to the features of a cross-validation cohort, it reproduces the test-fold predictions of `main.py` exactly.

## PAM50 reference labels

`labels/pam50_labels.R` assigns the PAM50 reference labels with the robust PAM50 model of genefu (2.42.0). Expression values (FPKM for CPC and TCGA-PRAD, TPM of tumor foci for NADT-PRAD) are log2(x + 1) transformed, gene symbols are mapped to Entrez identifiers, the five-class probabilities are restricted to Basal, LumA, and LumB, and the subtype with the highest probability is assigned. The script labels each sample. For NADT-PRAD, patient labels are the majority subtype across the foci of each patient.

TCGA-PRAD FPKM values are available from the Genomic Data Commons (STAR workflow, GENCODE v36). NADT-PRAD expression is available from GEO (GSE152516_TPM.txt).

```shell
Rscript labels/pam50_labels.R TCGA-PRAD_FPKM.csv labels/output/tcga
Rscript labels/pam50_labels.R GSE152516_TPM.txt labels/output/nadt
```

## Evaluation

`evaluate.py` computes all reported metrics from patient-level prediction files with the columns `Name`, `True Label` (0 = Basal, 1 = LumA, 2 = LumB), and `Probability Class 0-2`. Cross-validation files also carry a `Fold` column holding the test fold of each patient. External files carry a lowercase `fold` column, which records the model used and is not a partition.

- **Fold-mean AUC.** Mean and SD (ddof = 1) of the macro-AUCs computed within each test fold. Its 95% CI resamples patients within each test fold and reference subtype and averages the five fold AUCs in each resample.
- **Pooled out-of-fold AUC.** Macro-AUC computed once from the out-of-fold predictions of all patients, used for the class-specific results.
- **External cohort.** Macro-AUC across all patients, with patients resampled within each reference subtype.
- **Operating performance.** Balanced accuracy, macro-F1, one-vs-rest AUC, sensitivity, specificity, precision, F1, and the number of patients predicted per class, with the confusion matrix.
- **Confidence intervals.** Percentile intervals from 1,000 bootstrap resamples (seed 1). They are conditional on the trained models and do not include retraining variability.

```shell
python evaluate.py --pred predictions/cpc.csv predictions/tcga.csv predictions/nadt.csv \
    --cohort CPC TCGA NADT --output_dir results/metrics
```

## Experiments and configuration files

Every experiment has its own configuration file and is run with `python main.py --config <file>`. `bash scripts/run_all.sh` runs all of them. Values in a configuration file override the defaults in `main.py`, and command-line flags override the configuration file. Each configuration file exists for CPC (`*_cpc.yaml`) and TCGA-PRAD (`*_tcga.yaml`).

| Experiment | Configuration file |
| --- | --- |
| HTS-Former | `hts_former_<cohort>.yaml` |
| Ablation: without CATA | `ablation_wo_cata_<cohort>.yaml` |
| Ablation: original RetCCL features, without the first stage | `ablation_retccl_frozen_<cohort>.yaml` (one feature set in `features/<COHORT>_retccl`) |
| Control: tile order permuted during training and at evaluation | `control_random_order_<cohort>.yaml` |
| Control: compact grid completed with masked zeros | `control_zero_padding_<cohort>.yaml` |
| Control: tiles placed at their WSI coordinates | `control_coordinate_grid_<cohort>.yaml` (tile coordinates in `features/<COHORT>/h5/<slide_id>.h5`) |
| Competing methods (ABMIL, ATTMIL, CLAM-MB, TransMIL, MambaMIL, PSA-MIL, FourierMIL, GDF-MIL, AEM) | `baseline_<method>_<cohort>.yaml` |

All competing methods use the same fold-specific instance encoders, splits, random seed, and training settings as HTS-Former and differ only in the aggregation architecture.

## CATA options

| Option | Values | Meaning |
| --- | --- | --- |
| `cata_mode` | `replicate` | Tiles on a compact square grid in raster-scan order, completed with copies of the first tiles as in TransMIL (HTS-Former) |
| | `zeromask` | The same grid completed with zeros. Padded positions are masked in the criss-cross attention and reset to zero after the convolutions |
| | `coord` | Each tile at its position in the WSI on the bounding-box grid, with empty positions treated as in `zeromask`. Requires the tile coordinates (`h5_dir`, dataset `coords` in the order of the feature rows) |
| `cc_softmax` | `query` | Criss-cross attention normalized across the query positions of each column (HTS-Former) |
| | `key` | Criss-cross attention normalized over the positions of the criss-cross path of each query (used by the `zeromask` and `coord` controls) |
| `group_shuffle` | `true` / `false` | Permute the tile order within each bag during training |
| `eval_shuffle` | `true` / `false` | Permute the tile order also at checkpoint selection and testing, with a permutation fixed by the random seed and the slide identifier |

In all modes, grids smaller than 7 × 7 are completed with zeros, and the attention output of each criss-cross block is added to its input through a learnable weight initialized to zero.

## Outputs

Each run writes the following files to `<model_path>/<project>/<title>/`.

| File | Content |
| --- | --- |
| `config_used.yaml` | Resolved configuration of the run |
| `split_manifest.csv` | Training, checkpoint-selection, and test slides of each fold |
| `fold_<k>_model_best_auc.pt` | Selected bag-classifier checkpoint of fold `k` |
| `TEST_RESULT_PATIENT_BASED_FOLD_<k>.csv` | Predicted probabilities of the test patients of fold `k` |
| `TEST_RESULT_PATIENT_BASED_FINAL.csv` | Out-of-fold predictions of all patients, with their fold |

The log reports both the fold-mean and the pooled out-of-fold macro-AUC.

## Released model

The TCGA-PRAD model of fold 3, which was applied to NADT-PRAD, is attached to the [GitHub release](https://github.com/Eduzwlab/HTS-Former/releases). Download both files into `checkpoints/`:

```text
checkpoints/
├── tcga_fold3_instance_encoder.pt   # instance encoder (ResNet50) of TCGA-PRAD fold 3
└── tcga_fold3_bag_classifier.pt     # bag classifier of TCGA-PRAD fold 3
```

Both checkpoints correspond to fold 3.

The checkpoints of the cross-validation folds are available from the corresponding author upon reasonable request.

## Predictions

`predictions/` contains the patient-level predictions used for all analyses: the out-of-fold predictions of CPC (pseudonymized identifiers) and TCGA-PRAD and the NADT-PRAD predictions. Each row holds the patient identifier, the test fold, the probabilities of Basal, LumA, and LumB, the predicted subtype, and the reference PAM50 subtype. `evaluate.py` recomputes the classification metrics from these files.

CPC images and features cannot be shared because of hospital regulations. TCGA-PRAD and NADT-PRAD are publicly available.

## Acknowledgements

The training framework builds on [MHIM-MIL](https://github.com/DearCaat/MHIM-MIL), and the Transformer layers and the convolutional positional module that CATA extends are adapted from [TransMIL](https://github.com/szc19990412/TransMIL). The criss-cross attention in CATA follows [CCNet](https://github.com/speedinghzl/CCNet). Implementations of the competing methods are adapted from their official repositories ([CLAM](https://github.com/mahmoodlab/CLAM), [MambaMIL](https://github.com/isyangshu/MambaMIL)); PSA-MIL, FourierMIL, GDF-MIL, and AEM are adapted from the implementations released with the original papers. The instance encoder is initialized from [RetCCL](https://github.com/Xiyue-Wang/RetCCL). We thank the authors for making their code available.

## License

This project is released under the license in [LICENSE.txt](LICENSE.txt).
