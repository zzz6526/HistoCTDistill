__all__ = [
    "GenericDataset",
    "StageLoader",
    'PatchBag',
    'get_loader'
]

import os

import pandas as pd
import numpy as np
from mmengine import Config

from mm.dataset.dataset import GenericDataset
from mm.dataset.patch_bag import PatchBag
from mm.dataset.stage_loader import StageLoader
from mm.dataset.to_incomplete import ToIncomplete


def get_loader(cfg, fold):
    complete_datasets = []
    only_ct_datasets = []
    val_datasets = []
    train_datasets = cfg.dataset.train_datasets
    outer_val_datasets = cfg.dataset.outer_val_datasets

    for train_dataset in train_datasets:
        data_root_dir = train_dataset.data_root_dir
        complete_datasets.append(GenericDataset.from_data_root_dir(
            data_root_dir, cfg.dataset.radiomics_group, fold=fold, modal='complete', mode='train'))
        only_ct_datasets.append(GenericDataset.from_data_root_dir(
            data_root_dir, cfg.dataset.radiomics_group, fold=fold, modal='only_ct', mode='train'))

        # inner validation
        val_datasets.append(GenericDataset.from_data_root_dir(
            data_root_dir, cfg.dataset.radiomics_group, fold=fold, modal='complete', mode='val'))
        val_datasets.append(GenericDataset.from_data_root_dir(
            data_root_dir, cfg.dataset.radiomics_group, fold=fold, modal='only_ct', mode='val'))

    if outer_val_datasets is not None:
        list_data_root_dir = [val_dataset.data_root_dir for val_dataset in outer_val_datasets]
        val_datasets.append(GenericDataset.from_data_root_dir(list_data_root_dir, cfg.dataset.radiomics_group))

    train_complete = GenericDataset.merge(complete_datasets)
    train_only_ct = GenericDataset.merge(only_ct_datasets)
    val = GenericDataset.merge(val_datasets)
    GenericDataset.normalize_radiomics_feat([train_complete, train_only_ct], [val])
    train_complete = train_complete.build_loader(cfg.dataset.weight_sample, 'train')
    train_only_ct = train_only_ct.build_loader(cfg.dataset.weight_sample, 'train')

    train_loader = StageLoader(
        (train_complete, cfg.dataset.complete_epochs, ToIncomplete(cfg)),
        (train_only_ct, cfg.dataset.only_ct_epochs, None)
    )
    val_loader = val.build_loader(False, 'val')
    return train_loader, val_loader


if __name__ == '__main__':
    cfg = Config.fromfile('/user/scripts/train/default.py')
    train, val = get_loader(cfg, 0)
    for x in train:
        print(x)
