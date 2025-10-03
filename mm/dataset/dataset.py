import json
import os
from os.path import join, exists

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, RandomSampler, SequentialSampler

from mm.utils import load_json, load_hdf5, check_dataframe

default_radiomics_group = [["shape"], ["firstorder"], ["original"], ["log"], ["wavelet"]]


def verify_col(col, keys):
    for key in keys:
        if key in col:
            return True
    return False


class GenericDataset(Dataset):
    def __init__(self, dataset_df, radiomics_feat_df, radiomics_group):
        radiomics_group = radiomics_group
        self.radiomics_group = radiomics_group
        self.dataset_df = dataset_df
        case_ids = dataset_df['case_id'].tolist()
        self.radiomics_feat_df = radiomics_feat_df
        if 'case_id' in self.radiomics_feat_df.columns:
            self.radiomics_feat_df = self.radiomics_feat_df.set_index("case_id", drop=True)
        self.radiomics_feat_df = self.radiomics_feat_df.loc[case_ids]

        all_cols = self.radiomics_feat_df.columns.tolist()
        all_cols = list(filter(lambda x: len(x.split('_')) > 2 and 'diagnostics' not in x, all_cols))
        cols_group = []
        verified_cols = []
        for keys in radiomics_group:
            cols = [col for col in all_cols if col not in verified_cols and verify_col(col, keys)]
            cols.sort()
            cols_group.append(cols)
            verified_cols.extend(cols)
        self.cols_group = cols_group
        verified_cols.sort()
        self.radiomics_feat_df = self.radiomics_feat_df[verified_cols]

    @staticmethod
    def from_data_root_dir(list_data_root_dir, radiomics_group, fold=None, modal='complete', mode='train'):
        if not isinstance(list_data_root_dir, (list, tuple)):
            list_data_root_dir = [list_data_root_dir]
        list_dataset_df = []
        list_radiomics_df = []
        for data_root_dir in list_data_root_dir:
            if fold is None:
                dataset_df_path = join(data_root_dir, 'dataset.csv')
            else:
                assert isinstance(fold, int), "fold must be an integer"
                dataset_df_path = join(data_root_dir, 'splits', modal, f'fold_{fold}', f'{mode}.csv')
            assert exists(dataset_df_path), f"Dataset file {dataset_df_path} does not exist"
            dataset_df = pd.read_csv(dataset_df_path)
            radiomics_df_path = join(data_root_dir, 'radiomics_features', 'radiomics_features.csv')
            radiomics_df = pd.read_csv(radiomics_df_path)
            dataset_df['data_root_dir'] = np.full(len(dataset_df), data_root_dir)
            list_dataset_df.append(dataset_df)
            list_radiomics_df.append(radiomics_df)
        dataset_df = pd.concat(list_dataset_df, axis=0)
        radiomics_df = pd.concat(list_radiomics_df, axis=0)
        return GenericDataset(dataset_df, radiomics_df, radiomics_group)

    @staticmethod
    def merge(datasets):
        dataset_df_list = []
        radiomics_feat_df_list = []
        for dataset in datasets:
            assert isinstance(dataset, GenericDataset), "All datasets must be of type GenericDataset"
            dataset_df_list.append(dataset.dataset_df)
            radiomics_feat_df_list.append(dataset.radiomics_feat_df)
        dataset_df = pd.concat(dataset_df_list, axis=0)
        radiomics_feat_df = pd.concat(radiomics_feat_df_list, axis=0)
        return GenericDataset(dataset_df, radiomics_feat_df, datasets[0].radiomics_group)

    def __len__(self):
        return len(self.dataset_df)

    def get_scaler(self):
        scalars = StandardScaler().fit(self.radiomics_feat_df)
        return (scalars,)

    def apply_scaler(self, scalar):
        scalar = scalar[0]
        transformed = scalar.transform(self.radiomics_feat_df)
        self.radiomics_feat_df = pd.DataFrame(
            transformed, columns=self.radiomics_feat_df.columns, index=self.radiomics_feat_df.index
        )

    @staticmethod
    def normalize_radiomics_feat(train_datasets, val_datasets=None):
        _df = pd.concat([train_dataset.radiomics_feat_df for train_dataset in train_datasets], axis=0)
        scalars = (StandardScaler().fit(_df),)

        for train_dataset in train_datasets:
            train_dataset.apply_scaler(scalars)
        if val_datasets is not None:
            for val_dataset in val_datasets:
                assert isinstance(val_dataset, GenericDataset), "All datasets must be of type GenericDataset"
                val_dataset.apply_scaler(scalars)

    def make_weights(self):
        N = len(self)
        n_classes = len(set(self.dataset_df['response']))
        cls_ids = [[] for _ in range(n_classes)]
        for i in range(N):
            cls_ids[int(self.dataset_df.iloc[i]['response'])].append(i)
        weight_per_class = [N / len(cls_ids[c]) for c in range(n_classes)]
        weights = [weight_per_class[int(self.dataset_df.iloc[i]['response'])] for i in range(N)]
        return torch.DoubleTensor(weights)

    def summary(self):
        n_classes = len(set(self.dataset_df['response']))
        complete_df = self.dataset_df[~self.dataset_df['slides_feat'].isna()]
        only_ct_df = self.dataset_df[self.dataset_df['slides_feat'].isna()]
        n_samples = len(self)
        n_complete = len(complete_df)
        n_only_ct = len(only_ct_df)

        print(f'n_samples: {n_samples}, complete: {n_complete}, only_ct: {n_only_ct}')

        for modal, df in zip(['complete', 'only_ct'], [complete_df, only_ct_df]):
            print(f'{modal}:')
            for c in range(n_classes):
                n_c = len(df[int(df['response']) == c])
                print(f'\tclass {c}: {n_c}')

    def __getitem__(self, idx):
        data = self.dataset_df.iloc[idx]
        case_id = data['case_id']
        label = int(data['response'])
        data_root_dir = data['data_root_dir']

        if not pd.isna(data['slides_feat']):
            slides = data['slides_feat'].split(';')
            he_bag = np.concatenate(
                [load_hdf5(os.path.join(data_root_dir, "slides_feat", 'h5_files', slide), "features")
                 for slide in slides], axis=0)
            modal = 'complete'
        else:
            he_bag = None
            modal = 'only_ct'

        radiomics_feat = self.radiomics_feat_df.loc[case_id]
        ct_feats = [radiomics_feat[cols].to_numpy().astype(np.float32) for cols in self.cols_group]
        ct_feats.append(load_hdf5(os.path.join(data_root_dir, "deep_feat", 'h5_files', data['deep_feat']), "features"))

        return dict(
            he_bag=he_bag,
            ct_feats=ct_feats,
            label=label,
            cohort=case_id.split('_')[0],
            modal=modal
        )

    def build_loader(self, weight_sample, mode="train"):
        if mode == "train":
            if weight_sample:
                sampler = WeightedRandomSampler(self.make_weights(), len(self))
            else:
                sampler = RandomSampler(self)
        else:
            sampler = SequentialSampler(self)
        return DataLoader(
            self,
            batch_size=1,
            sampler=sampler,
            collate_fn=simple_collate_fn,
            num_workers=4
        )


def to_tensor(x):
    if isinstance(x, list):
        return [to_tensor(o) for o in x]
    elif isinstance(x, dict):
        return {k: to_tensor(v) for k, v in x.items()}
    elif isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
        if x.dtype == torch.float64:
            x = x.to(torch.float32)
        return x
    else:
        return x


def simple_collate_fn(batch):
    he_bag = to_tensor(batch[0]["he_bag"])
    ct_feats = to_tensor(batch[0]["ct_feats"])
    label = torch.tensor((batch[0]["label"],), dtype=torch.long)
    inputs = dict(
        he_bag=he_bag,
        ct_feats=ct_feats,
        label=label
    )
    attrs = [
        dict(cohort=b['cohort'], modal=b['modal'])
        for b in batch
    ]
    return inputs, attrs

if __name__ == '__main__':
    dataset = GenericDataset.from_data_root_dir(
        ['/user/dataset/nac_yunnan/','/user/dataset/nac_sichuan/'],
        radiomics_group=default_radiomics_group,
        fold=0,
        modal='complete',
        mode='train'
    )
    print(dataset[0])