import os
from os.path import exists

import pandas as pd
from mmengine import HOOKS
from mmengine.hooks import Hook

from mm.globals import MetricsHub


@HOOKS.register_module()
class LogMetrics(Hook):
    priority = "LOWEST"

    def __init__(self, log_keys):
        self.log_keys = log_keys
        self.log_files = [f"{log_key.replace('/', '_')}.csv" for log_key in log_keys]
        self.metrics_hub = MetricsHub.get_val_metrics_hub()

        self.results_dir = None
        self.exp_name = None
        self.fold = None
        self.result_files = []

        self.df = []

    def before_train(self, runner):
        cfg = runner.cfg
        self.results_dir = cfg.results_dir
        self.exp_name = cfg.exp_name
        self.fold = cfg.fold
        for log_file in self.log_files:
            result_file = os.path.join(self.results_dir, self.exp_name, log_file)
            if exists(result_file):
                df = pd.read_csv(result_file)
            else:
                df = pd.DataFrame()
            self.result_files.append(result_file)
            self.df.append(df)

    def after_val_epoch(self, runner, metrics=None) -> None:
        epoch = runner.epoch + 1
        for log_key, df in zip(self.log_keys, self.df):
            try:
                v = self.metrics_hub.get_scalar(log_key).current()
            except:
                v = f'not found'
            if v is not None:
                df.loc[self.fold, "fold"] = self.fold
                df.loc[self.fold, f'epoch_{epoch:03d}'] = v

    def after_train(self, runner) -> None:
        for df, result_file in zip(self.df, self.result_files):
            df.to_csv(result_file, index=False)
