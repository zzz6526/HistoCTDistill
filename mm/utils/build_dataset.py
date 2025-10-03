import json
import os.path
from os import listdir
from os.path import join, exists

import numpy as np
import pandas as pd

from mm.utils.file_utils import check_dir, load_json, dump_json


def random_iterator(args, n_samples, cls_ids):
    np.random.seed(args.seed)
    train_frac, val_frac, test_frac = args.train_frac, args.val_frac, args.test_frac
    n_folds = args.n_folds * args.repeat
    custom_test_ids = args.custom_test_ids

    indices = np.arange(n_samples).astype(int)
    if custom_test_ids is not None:
        indices = np.setdiff1d(indices, custom_test_ids)

    for i in range(n_folds):
        all_val_idx = []
        all_test_idx = []
        sampled_train_idx = []

        if custom_test_ids is not None:
            all_test_idx.extend(custom_test_ids)

        for c in range(len(cls_ids)):
            n_val = int(len(cls_ids[c]) * val_frac)
            n_test = int(len(cls_ids[c]) * test_frac)
            possible_indices = np.intersect1d(cls_ids[c], indices)
            val_idx = np.random.choice(possible_indices, n_val, replace=False)

            remaining_idx = np.setdiff1d(possible_indices, val_idx)
            all_val_idx.extend(val_idx)

            if custom_test_ids is None:
                test_idx = np.random.choice(remaining_idx, n_test, replace=False)
                remaining_idx = np.setdiff1d(remaining_idx, test_idx)
                all_test_idx.extend(test_idx)

            sampled_train_idx.extend(remaining_idx)

        yield sampled_train_idx, all_val_idx, all_test_idx




def build_raw_data_list(cohort, work_dir, csv_path, slide_dir, ct_dir, **kwargs):
    data_list = []
    csv = pd.read_csv(csv_path)

    for idx, row in csv.iterrows():
        case_id = row["case_id"]
        ct = None
        slides = None
        if not row.isna()["HE"]:
            slides = row["HE"].split(';')
            slides = [join(slide_dir, slide) for slide in slides]

        if not row.isna()["CT"]:
            _ct = row["CT"]
            _ct = join(ct_dir, _ct)
            if exists(_ct):
                ct = join(_ct, listdir(_ct)[0])

        data = {
            "case_id": case_id,
            "slides": slides,
            "ct": ct,
            "label": int(row["Response"]),
            "cohort": cohort
        }
        data_list.append(data)

    metainfo = dict(
        classes=["0", "1"],
        radiomics_category=[["shape", "firstorder"], ["glcm"], ["glrlm"], ["glszm"], ["gldm"]],
    )
    anno = dict(
        metainfo=metainfo,
        data_list=data_list
    )
    dump_json(anno, join(work_dir, "raw.json"))


def cross_val_split(n_classes, data_list, cls_ids, seed, n_folds, repeat):
    np.random.seed(seed)
    n_samples = len(data_list)

    def iter_once():
        all_ids = np.arange(n_samples).astype(int)
        remaining_ids = cls_ids.copy()
        for fold in range(n_folds):
            val_ids = []
            for c in range(n_classes):
                if fold != n_folds - 1:
                    n = int(len(cls_ids[c]) / n_folds)
                    selected_ids = np.random.choice(remaining_ids[c], n, replace=False)
                else:
                    selected_ids = remaining_ids[c]
                remaining_ids[c] = np.setdiff1d(remaining_ids[c], selected_ids)
                val_ids.extend(selected_ids)

            train_ids = np.setdiff1d(all_ids, np.array(val_ids)).tolist()

            yield train_ids, val_ids

    for r in range(repeat):
        for ids in iter_once():
            yield ids


def split_dataset(work_dir, seed, n_folds, repeat):
    ann = load_json(join(work_dir, "processed.json"))
    metainfo = ann.get("metainfo")
    data_list = ann.get("data_list")
    n_classes = len(metainfo.get("classes"))
    cls_ids = [[] for _ in range(n_classes)]
    for idx, data in enumerate(data_list):
        cls = data.get("label")
        cls_ids[cls].append(idx)
    for fold, (train_ids, val_ids) in enumerate(cross_val_split(n_classes, data_list, cls_ids, seed, n_folds, repeat)):
        train_data_list = [data_list[idx].copy() for idx in train_ids]
        val_data_list = [data_list[idx].copy() for idx in val_ids]
        train_ann = dict(
            metainfo=metainfo.copy(),
            data_list=train_data_list
        )
        val_ann = dict(
            metainfo=metainfo.copy(),
            data_list=val_data_list
        )
        fold_path = join(work_dir, "fold_{}".format(fold))
        check_dir(fold_path)
        dump_json(train_ann, join(fold_path, "train.json"))
        dump_json(val_ann, join(fold_path, "val.json"))
