import argparse
import os
from os.path import join

from mmengine import Config

import mm
from mm.dataset import get_loader
from mm.utils import check_clear_dir

args = argparse.ArgumentParser()
args.add_argument("--cfg_dir", type=str, default="scripts/train")
args.add_argument("--cfg", type=str, default="default.py")
args = args.parse_args()

assert os.path.exists(os.path.join(args.cfg_dir, args.cfg)), "cfg file not found"

if __name__ == '__main__':
    cfg = Config.fromfile(os.path.join(args.cfg_dir, args.cfg))
    work_root = join(cfg.results_dir, cfg.exp_name)

    for fold in range(cfg.n_folds):
        work_dir = join(work_root, "fold_{}".format(fold))
        check_clear_dir(work_dir)
        cfg["work_dir"] = work_dir
        cfg["fold"] = fold

        train_loader, val_loader = get_loader(cfg, fold)

        runner = mm.utils.build_runner(
            cfg, train_loader, val_loader,
        )
        runner.train()

    pass
