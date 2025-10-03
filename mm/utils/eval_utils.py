import os
from os.path import join

import pandas as pd
import torch.nn.functional as F

from models.raw_MCAT import raw_MCAT
from utils.config import ModelConfig
from mm.utils.cuda import to_device
from utils.dataset_utils import get_simple_loader
from utils.utils import *


def initiate_model(results_dir, fold, min_loss=True):
    print('\nInit Model...', end=' ')
    model_args = ModelConfig(join(results_dir, "model_config.json")).load_config()
    model = raw_MCAT(**model_args.config)
    if min_loss:
        ckpt_path = join(results_dir, "s_{}_minloss_checkpoint.pt".format(fold))
    else:
        ckpt_path = join(results_dir, "s_{}_checkpoint.pt".format(fold))

    if not os.path.exists(ckpt_path):
        print("Fail!\ncheckpoint for {} not exists!".format(ckpt_path))
        return None
    else:
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt, strict=False)
        model = to_device(model)
        print("Done!")
        return model


def test(results_dir, split_dir, n_classes, min_loss=True):
    sg, n_folds, repeat = get_exists_split_generator(split_dir)
    mdf = MultiDataFrame(cols=["MCAT"])
    for r in range(repeat):
        res_dict = {}
        for fold in range(n_folds):
            idx = r * n_folds + fold
            print("Testing fold {}!".format(fold))
            model = initiate_model(results_dir, idx, min_loss=min_loss)

            print('\nInit Loaders...', end=' ')
            sg.generate_one_split()
            _, val_dset, _ = sg.get_split_dataset()
            loader = get_simple_loader(val_dset)
            print('Done!')

            print('\nInit loss function...', end=' ')
            loss_fn = torch.nn.CrossEntropyLoss()
            print('Done!')

            infer_df, metrics_dict = summary(model, loader, loss_fn, n_classes)

            infer_df.to_csv(join(results_dir, "infer_res_fold_{}.csv".format(idx)))

            for k, v in metrics_dict.items():
                if k not in res_dict.keys():
                    res_dict[k] = [v]
                else:
                    res_dict[k].append(v)

        for k, v in res_dict.items():
            res_dict[k] = np.array(v).mean()

        mdf.append(res_dict, "repeat_{}".format(r))

    mdf.to_csv(results_dir, prefix="mean_for_each_repeat_")



def summary(model, loader, loss_fn, n_classes):
    """

    :param model:
    :param loader:
    :param n_classes:
    :return: (patient_results, test_error, auc_score, aucs, df, acc_logger)
    """

    model.eval()
    total_correct = 0.
    total_samples = 0.
    val_loss = 0.

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    all_preds = np.zeros(len(loader))

    case_ids = loader.dataset.df['case_id']
    for idx, (he_feat_bag, ct_feat_list, label) in enumerate(loader):
        with torch.no_grad():
            logits, attn_score = model(he_feat_bag, ct_feat_list)

            probs = F.softmax(logits, dim=-1)
            Y_hat = torch.argmax(logits, dim=-1)
            correct = torch.eq(Y_hat, label).sum().item()
            total_correct += correct
            total_samples += label.size(0)

            loss = loss_fn(logits, label)
            loss_value = loss.item()
            val_loss += loss_value

            all_probs[idx] = probs.cpu().numpy()
            all_labels[idx] = label.item()
            all_preds[idx] = Y_hat.item()

    val_acc = total_correct / total_samples
    val_loss /= len(loader)
    metrics_dict = {
        "val_acc": val_acc,
        "val_loss": val_loss
    }

    infer_res_dict = {'case_id': case_ids, 'Y': all_labels, 'Y_hat': all_preds}
    for c in range(n_classes):
        infer_res_dict.update({'p_{}'.format(c): all_probs[:, c]})
    infer_res_df = pd.DataFrame(infer_res_dict)
    return infer_res_df, metrics_dict

