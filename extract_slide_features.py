import argparse
import os
import time

import h5py
import numpy as np
import openslide
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from process_utils.builder import get_encoder
from process_utils.dataset_h5 import Whole_Slide_Bag_FP
from process_utils.file_utils import save_hdf5

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def compute_w_loader(output_path, loader, model, verbose=0):
    """
    args:
        output_path: directory to save computed features (.h5 file)
        model: pytorch model
        verbose: level of feedback
    """
    if verbose > 0:
        print(f'processing a total of {len(loader)} batches'.format(len(loader)))

    mode = 'w'
    for count, data in enumerate(tqdm(loader)):
        with torch.inference_mode():
            batch = data['img']
            coords = data['coord'].numpy().astype(np.int32)
            batch = batch.to(device, non_blocking=True)

            features = model(batch)
            features = features.cpu().numpy().astype(np.float32)

            asset_dict = {'features': features, 'coords': coords}
            save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
            mode = 'a'

    return output_path


parser = argparse.ArgumentParser(description='Feature Extraction')
parser.add_argument('--slide_ext', type=str, default='.svs')
parser.add_argument('--data_root_dir', type=str, default=None)
parser.add_argument('--model_name', type=str, default='resnet18_pretrained',
                    choices=['resnet18_pretrained'])
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--no_auto_skip', default=False, action='store_true')
parser.add_argument('--target_patch_size', type=int, default=224)
args = parser.parse_args()

if __name__ == '__main__':
    feat_dir = os.path.join(args.data_root_dir, 'slides_feat')
    patch_dir = os.path.join(args.data_root_dir, 'patches')
    slide_dir = os.path.join(args.data_root_dir, 'slides')

    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(os.path.join(feat_dir, 'pt_files'), exist_ok=True)
    os.makedirs(os.path.join(feat_dir, 'h5_files'), exist_ok=True)
    dest_files = os.listdir(os.path.join(feat_dir, 'pt_files'))

    model, img_transforms = get_encoder(args.model_name, target_img_size=args.target_patch_size)

    _ = model.eval()
    model = model.to(device)

    loader_kwargs = {'num_workers': 8, 'pin_memory': True} if device.type == "cuda" else {}

    patches = os.listdir(patch_dir)
    total = len(patches)

    for patch in tqdm(patches):
        slide_id = os.path.splitext(patch)[0]
        bag_name = slide_id + '.h5'
        h5_file_path = os.path.join(patch_dir, patch)
        slide_file_path = os.path.join(slide_dir, slide_id + args.slide_ext)
        print('\nprogress: {}/{}'.format(patch, total))
        print(slide_id)

        if not args.no_auto_skip and slide_id + '.pt' in dest_files:
            print('skipped {}'.format(slide_id))
            continue

        output_path = os.path.join(feat_dir, 'h5_files', bag_name)
        time_start = time.time()
        wsi = openslide.open_slide(slide_file_path)
        dataset = Whole_Slide_Bag_FP(file_path=h5_file_path,
                                     wsi=wsi,
                                     img_transforms=img_transforms)

        loader = DataLoader(dataset=dataset, batch_size=args.batch_size, **loader_kwargs)
        output_file_path = compute_w_loader(output_path, loader=loader, model=model, verbose=1)

        time_elapsed = time.time() - time_start
        print('\ncomputing features for {} took {} s'.format(output_file_path, time_elapsed))

        with h5py.File(output_file_path, "r") as file:
            features = file['features'][:]
            print('features size: ', features.shape)
            print('coordinates size: ', file['coords'].shape)

        features = torch.from_numpy(features)
        bag_base, _ = os.path.splitext(bag_name)
        torch.save(features, os.path.join(feat_dir, 'pt_files', bag_base + '.pt'))
