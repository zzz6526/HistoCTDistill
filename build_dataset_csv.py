import argparse
import os

import pandas as pd
import torch

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

parser = argparse.ArgumentParser(description='Build csv file for dataset')
parser.add_argument('--data_root_dir', type=str, default=None)
args = parser.parse_args()

if __name__ == '__main__':
    deep_feat_dir = os.path.join(args.data_root_dir, 'deep_feat', 'h5_files')
    slides_feat_dir = os.path.join(args.data_root_dir, 'slides_feat', 'h5_files')

    df = pd.read_csv(os.path.join(args.data_root_dir, 'processed.csv'))
    total = len(df)

    radiomics_path = os.path.join(args.data_root_dir, 'radiomics_features', 'radiomics_features.csv')
    radiomics_df = pd.read_csv(radiomics_path)
    ct_with_radiomics_feat = set(radiomics_df['case_id'])

    results = pd.DataFrame(columns=['case_id', 'deep_feat', 'slides_feat', 'response'])
    count = 0

    for idx, row in df.iterrows():
        case_id = row['case_id']
        print(f'\nProcessing {case_id}: {idx + 1}/{total}')
        if os.path.exists(os.path.join(deep_feat_dir, f'{case_id}.h5')) and case_id in ct_with_radiomics_feat:
            results.loc[count, 'case_id'] = case_id
            results.loc[count, 'deep_feat'] = f'{case_id}.h5'
            if not pd.isna(row['slides']):
                slides = row['slides'].split(';')
                _slides = []
                for slide in slides:
                    slide_id = os.path.splitext(os.path.basename(slide))[0]
                    if os.path.exists(os.path.join(slides_feat_dir, f'{slide_id}.h5')):
                        _slides.append(f'{slide_id}.h5')
                results.loc[count, 'slides_feat'] = ';'.join(_slides)
            results.loc[count, 'response'] = row['response']
            count += 1

    results.to_csv(os.path.join(args.data_root_dir, 'dataset.csv'), index=False)
