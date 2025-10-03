import pdb
import os
import pandas as pd
import argparse
import numpy as np

parser = argparse.ArgumentParser(description='Creating splits')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of labels (default: 1)')
parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
parser.add_argument('--k', type=int, default=5, help='number of folds (default: 5)')
parser.add_argument('--r', type=int, default=1, help='number of repeats (default: 1)')
parser.add_argument('--data_root_dir', type=str)

args = parser.parse_args()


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


def create_splits(args, data_csv, split_dir):
    label_set = set(data_csv['response'])
    n_classes = len(label_set)
    n_samples = len(data_csv)
    cls_ids = [[] for _ in range(n_classes)]
    for idx, label in enumerate(data_csv['response']):
        cls_ids[int(label)].append(idx)

    for r in range(args.r):
        all_ids = np.arange(n_samples).astype(np.uint32)
        remaining_ids = cls_ids.copy()
        for f in range(args.k):
            _split_dir = os.path.join(split_dir, f'fold_{r * args.k + f}')
            os.makedirs(_split_dir, exist_ok=True)
            val_ids = []
            for c in range(n_classes):
                if f != args.k - 1:
                    n = int(len(cls_ids[c]) / args.k)
                    selected_ids = np.random.choice(remaining_ids[c], n, replace=False)
                else:
                    selected_ids = remaining_ids[c]
                remaining_ids[c] = np.setdiff1d(remaining_ids[c], selected_ids)
                val_ids.extend(selected_ids)

            train_ids = np.setdiff1d(all_ids, np.array(val_ids)).tolist()
            train_set = data_csv.iloc[train_ids]
            val_set = data_csv.iloc[val_ids]
            train_set.to_csv(os.path.join(_split_dir, 'train.csv'), index=False)
            val_set.to_csv(os.path.join(_split_dir, 'val.csv'), index=False)


if __name__ == '__main__':
    data_csv = pd.read_csv(args.data_root_dir + 'dataset.csv')
    complete_csv = data_csv.loc[~data_csv['slides_feat'].isna()]
    only_ct_csv = data_csv.loc[data_csv['slides_feat'].isna()]
    create_splits(args, complete_csv, os.path.join(args.data_root_dir, 'splits', 'complete'))
    create_splits(args, only_ct_csv, os.path.join(args.data_root_dir, 'splits', 'only_ct'))
