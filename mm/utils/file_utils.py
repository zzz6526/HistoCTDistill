import json
import os
import shutil
from os.path import split, exists, dirname

import h5py
import pandas as pd


def copy_folder(src, dst):
    shutil.copytree(src, dst, dirs_exist_ok=True)


def move_folder(src, dst):
    for root, dirs, files in os.walk(src):
        target_path = os.path.join(dst, os.path.relpath(root, src))
        os.makedirs(target_path, exist_ok=True)

        # 移动文件
        for file in files:
            source_file = os.path.join(root, file)
            target_file = os.path.join(target_path, file)
            shutil.move(source_file, target_file)


def move_folders(folders, tgt):
    for folder in folders:
        move_folder(folder, tgt)


def check_clear_dir(folder_path):
    check_dir(folder_path)
    # 遍历文件夹中的所有文件和子文件夹
    for filename in os.listdir(folder_path):
        # 获取文件的完整路径
        file_path = os.path.join(folder_path, filename)
        # 如果是文件，直接删除
        if os.path.isfile(file_path):
            os.remove(file_path)
            # 如果是文件夹，递归处理
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)


def check_dir(*args):
    for o in args:
        if not os.path.exists(o):
            os.makedirs(o)


def save_hdf5(output_path, asset_dict, attr_dict=None, mode='a'):
    dir_path, _ = split(output_path)
    check_dir(dir_path)
    file = h5py.File(output_path, mode)
    for key, val in asset_dict.items():
        data_shape = val.shape
        if key not in file:
            data_type = val.dtype
            chunk_shape = (1,) + data_shape[1:]
            maxshape = (None,) + data_shape[1:]
            dset = file.create_dataset(key, shape=data_shape, maxshape=maxshape, chunks=chunk_shape, dtype=data_type)
            dset[:] = val
            if attr_dict is not None:
                if key in attr_dict.keys():
                    for attr_key, attr_val in attr_dict[key].items():
                        dset.attrs[attr_key] = attr_val
        else:
            dset = file[key]
            dset.resize(len(dset) + data_shape[0], axis=0)
            dset[-data_shape[0]:] = val
    file.close()
    return output_path


def load_hdf5(path, key):
    assert exists(path)
    with h5py.File(path, 'r') as hdf5_file:
        return hdf5_file[key][:]


def load_json(path):
    assert exists(path)
    with open(path, "r") as fp:
        return json.load(fp)


def dump_json(obj, path):
    assert str(path).endswith(".json")
    target_dir = dirname(path)
    check_dir(target_dir)
    with open(path, "w") as fp:
        json.dump(obj, fp)


def check_dataframe(csv):
    if not isinstance(csv, pd.DataFrame):
        assert exists(csv)
        csv = pd.read_csv(csv)
    return csv


class CSVHandler:
    instances = []

    def __init__(self, csv_path, index=None, rebuild=False):
        self.csv_path = csv_path
        self.index = index
        if not os.path.exists(csv_path) or rebuild:
            self.csv = pd.DataFrame()
            self.count = 0
        else:
            self.csv = pd.read_csv(csv_path)
            if index is not None and index in self.csv.columns:
                self.csv.set_index(index, inplace=True)
            self.count = len(self.csv)
            self.csv = self.csv.T

        CSVHandler.instances.append(self)

    def contain(self, case):
        return case in self.csv.columns

    def add_row(self, row, index=None):
        name = index or self.count
        self.count += 1
        series = pd.Series(row, name=name)
        self.csv = self.csv.join(series, how="outer")

    def save(self):
        kwargs = dict(
            index=self.index is not None,
            index_label=self.index,
        )
        self.csv.T.to_csv(self.csv_path, **kwargs)

    def __str__(self):
        return str(self.csv.T)
