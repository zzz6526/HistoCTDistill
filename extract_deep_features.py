import argparse
import os
import time
import SimpleITK as sitk

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Resize, Normalize
from tqdm import tqdm

from process_utils.builder import get_encoder
from process_utils.dataset_h5 import Whole_Slide_Bag_FP
from process_utils.file_utils import save_hdf5

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def build_inputs(ct_path):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(ct_path))
    image = reader.Execute()
    mask = sitk.ReadImage(os.path.join(ct_path, "Untitled.nii.gz"))
    image = sitk.GetArrayFromImage(image)
    mask = sitk.GetArrayFromImage(mask)
    mask = np.where(mask > 0, 1, 0)
    areas = np.sum(mask, axis=(1, 2))
    valid_slice = np.argmax(areas)

    image = image[valid_slice, :, :]
    image = np.stack([image, image, image], axis=0)
    image = image.astype(np.uint8)
    image = image.astype(np.float32) / 255.0
    image = torch.from_numpy(image)
    image = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
    image = Resize(224)(image)

    image = image.unsqueeze(0)
    return image


parser = argparse.ArgumentParser(description='Feature Extraction')
parser.add_argument('--data_root_dir', type=str, default=None)
parser.add_argument('--model_name', type=str, default='vgg19_pretrained', choices=['vgg19_pretrained'])
parser.add_argument('--no_auto_skip', default=False, action='store_true')
parser.add_argument('--target_patch_size', type=int, default=224)
args = parser.parse_args()

if __name__ == '__main__':
    feat_dir = os.path.join(args.data_root_dir, 'deep_feat')

    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(os.path.join(feat_dir, 'pt_files'), exist_ok=True)
    os.makedirs(os.path.join(feat_dir, 'h5_files'), exist_ok=True)
    dest_files = os.listdir(os.path.join(feat_dir, 'pt_files'))

    model, _ = get_encoder(args.model_name, target_img_size=args.target_patch_size)

    _ = model.eval()
    model = model.to(device)

    loader_kwargs = {'num_workers': 8, 'pin_memory': True} if device.type == "cuda" else {}

    input_csv = os.path.join(args.data_root_dir, 'processed.csv')
    df = pd.read_csv(input_csv)
    total = len(df)

    for idx, row in df.iterrows():
        case_id = row['case_id']
        ct_path = row['ct']
        print(f'\nProcessing {case_id}: {idx + 1}/{total}')
        if pd.isna(ct_path):
            print(f'{case_id} has no CT scan, skipping')
            continue

        if not args.no_auto_skip and case_id + '.pt' in dest_files:
            print(f'{case_id} already processed, skipping')
            continue

        ct_path = os.path.join(args.data_root_dir, 'ct', ct_path)
        output_path = os.path.join(feat_dir, 'h5_files', case_id + '.h5')
        try:
            image = build_inputs(ct_path)

            image = image.to(device, non_blocking=True)
            features = model(image)
            features = features.squeeze().cpu().detach().numpy().astype(np.float32)

            asset_dict = {'features': features}
            save_hdf5(output_path, asset_dict, attr_dict=None, mode='w')

            with h5py.File(output_path, "r") as file:
                features = file['features'][:]
                print(f'Features shape: {features.shape}')

            features = torch.from_numpy(features)
            torch.save(features, os.path.join(feat_dir, 'pt_files', case_id + '.pt'))
        except Exception as e:
            print(f'Error processing {case_id}: {e}')
