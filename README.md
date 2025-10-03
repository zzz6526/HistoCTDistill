# HistoCTDistill

## Environment

Create and activate the environment with the provided config:

```bash
conda env create -f multi.yaml
conda activate multi
```

## Preprocess

### Dataset file structure

First, organize your dataset as below:

```
DATA_ROOT_DIR
├── ct
│   ├── CT01
│   │   ├── 00001.dcm
│   │   ├── 00002.dcm
│   │   ├── 00003.dcm
│   │   ├── ...
│   │   └── Untitled.nii.gz
│   ├── CT02
│   │   ├── 00001.dcm
│   │   ├── 00002.dcm
│   │   ├── 00003.dcm
│   │   ├── ...
│   │   └── Untitled.nii.gz
│   └── ...
├── slides
│   ├── SLIDE01.svs
│   ├── SLIDE02.svs
│   ├── SLIDE03.svs
│   └── ...
└── processed.csv
```

`DATA_ROOT_DIR` is the dataset root. Under `ct/`, each subfolder contains DICOM slices (`.dcm`) for a CT volume and the corresponding tumor ROI mask `Untitled.nii.gz`. Under `slides/`, place whole-slide images (`.svs`).  
`processed.csv` contains one row per case with the case ID, CT folder, slide paths, and NAC response label:

| case_id       | ct   | slides                  | response |
| ------------- | ---- | ----------------------- | -------- |
| [COHORT]_0000 | CT01 | SLIDE01.svs             | 0        |
| [COHORT]_0001 | CT02 |                         | 0        |
| [COHORT]_0002 | CT03 | SLIDE02.svs;SLIDE03.svs | 1        |

> `COHORT` indicates the data source/site. If a case has no slide, leave `slides` empty. For multiple slides, join with `;`.

### Slide feature extraction

Run the following to generate WSI patches (and visualizations):

```bash
python create_patch.py --data_root_dir DATA_ROOT_DIR --seg --stitch --patch
```

This creates `mask/`, `patches/`, and `stitches/` under `DATA_ROOT_DIR`. The `mask/` and `stitches/` folders visualize the patching results. Patch metadata are saved in `patches/`:

```
DATA_ROOT_DIR/patches
├── SLIDE01.h5
├── SLIDE02.h5
├── SLIDE03.h5
└── ...
```

Each `.h5` stores all patch locations and sizes.

Then extract patch-level features:

```bash
python extract_slide_features.py --data_root_dir DATA_ROOT_DIR
```

This creates `slides_feat/`:

```
DATA_ROOT_DIR/slides_feat
├── h5_files
│   ├── SLIDE01.h5
│   ├── SLIDE02.h5
│   ├── SLIDE03.h5
│   └── ...
└── pt_files
    ├── SLIDE01.pt
    ├── SLIDE02.pt
    ├── SLIDE03.pt
    └── ...
```

`h5_files/` stores features in HDF5 format; `pt_files/` stores the same in PyTorch format.

### CT feature extraction

Extract radiomics features:

```bash
python extract_radiomics_feat.py --data_root_dir DATA_ROOT_DIR
```

This creates `radiomics_features/` containing:
- `failed.csv` — cases where extraction failed
- `radiomics_features.csv` — successfully extracted radiomics features

Extract deep features:

```bash
python extract_deep_feat.py --data_root_dir DATA_ROOT_DIR
```

This creates `deep_feat/`:

```
DATA_ROOT_DIR/deep_feat
├── h5_files
│   ├── [COHORT]_0000.h5
│   ├── [COHORT]_0001.h5
│   ├── [COHORT]_0002.h5
│   └── ...
└── pt_files
    ├── [COHORT]_0001.pt
    ├── [COHORT]_0002.pt
    ├── [COHORT]_0003.pt
    └── ...
```

Each file is named by `case_id` from `processed.csv` and saved in both `.h5` and `.pt`.

> If a CT volume is a single slice, add `--pad`, e.g.  
> `python extract_radiomics_feat.py --data_root_dir DATA_ROOT_DIR --pad`

### Build the dataset CSV

Generate the final dataset descriptor:

```bash
python build_dataset_csv.py --data_root_dir DATA_ROOT_DIR
```

This writes `dataset.csv` under `DATA_ROOT_DIR`, excluding cases where feature extraction failed. The format:

| case_id       | deep_feat        | slides_feat            | response |
| :------------ | ---------------- | ---------------------- | -------- |
| [COHORT]_0000 | [COHORT]_0000.h5 | SLIDE00.h5;SLIDE01.h5; | 0        |
| [COHORT]_0001 | [COHORT]_0001.h5 |                        | 1        |
| [COHORT]_0002 | [COHORT]_0002.h5 | SLIDE03.h5             | 0        |

For training data, create CV splits:

```bash
python create_splits.py --data_root_dir DATA_ROOT_DIR
```

This writes `splits/`:

```
DATA_ROOT_DIR/splits
├── complete
│   ├── fold_0
│   │   ├── train.csv
│   │   └── val.csv
│   ├── fold_1
│   │   ├── train.csv
│   │   └── val.csv
│   ├── fold_2
│   │   ├── train.csv
│   │   └── val.csv
│   ├── fold_3
│   │   ├── train.csv
│   │   └── val.csv
│   └── fold_4
│       ├── train.csv
│       └── val.csv
└── only_ct
    ├── fold_0
    │   ├── train.csv
    │   └── val.csv
    ├── fold_1
    │   ├── train.csv
    │   └── val.csv
    ├── fold_2
    │   ├── train.csv
    │   └── val.csv
    ├── fold_3
    │   ├── train.csv
    │   └── val.csv
    └── fold_4
        ├── train.csv
        └── val.csv
```

`complete/` includes cases with **both** modalities; `only_ct/` includes cases with **CT only**.

## Configuration

Training/evaluation configs are under `scripts/train/`.

## Training

Run training with `mmtrain.py` and your chosen config.


## Metrics

### DistillerAccurate

`DistillerAccurate(n_classes, log_cohort='all', prefix=None, **kwargs)` logs teacher and student accuracy for the specified cohorts. It records overall accuracy `[prefix]/[model]_acc` and per-class accuracy `[prefix]/[model]_acc_[c]`, where `model ∈ {student, teacher0, teacher1}`.

`log_cohort='all'` logs all data; pass a list to restrict cohorts, e.g.:

```python
DistillerAccurate(n_classes=2, prefix='inner_val', log_cohort=['yunnan', 'sichuan'])
```

### LossLogger

`LossLogger(prefix, log_cohort='all')` logs losses for the specified cohorts as `[prefix]/[loss_name]`.

### ROC_AUC_Score

`ROC_AUC_Score(prefix, log_cohort='all', log_figure=True, **kwargs)` logs AUC (`[prefix]/[model]_auc`) for the specified cohorts. With `log_figure=True`, it also plots ROC curves.

### ConfusionMatrix

`ConfusionMatrix(n_classes, prefix, log_cohort='all', **kwargs)` plots confusion matrices for the specified cohorts.

## Custom Hooks

### LogMetrics

`LogMetrics(log_keys)` records selected metrics during training and writes per-fold CSVs under `results_dir/exp_name/`, one file per `log_key`.

Example:

```python
LogMetrics(log_keys=['inner_val/student_acc', 'inner_val/teacher0_acc', 'inner_val/teacher1_acc'])
```

This produces `inner_val_student_acc.csv`, `inner_val_teacher0_acc.csv`, and `inner_val_teacher1_acc.csv`

> `log_keys` must match the names shown in TensorBoard.

### LogMetricsCrossMethods

`LogMetricsCrossMethods(log_key, log_epoch=None)` collects a metric across experiments (columns = experiment names) at a chosen epoch and writes a CSV under `results_dir/`.

Example:

```python
LogMetricsCrossMethods(log_key='inner_val/student_acc', log_epoch=70)
```

This creates `inner_val_student_acc_all_methods.csv`.

> If `log_epoch=None`, the last epoch is used.
