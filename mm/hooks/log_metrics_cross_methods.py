import os
from os.path import exists

import pandas as pd
from mmengine import HOOKS
from mmengine.hooks import Hook

from mm.globals import MetricsHub


@HOOKS.register_module()
class LogMetricsCrossMethods(Hook):
    priority = "LOWEST"

    def __init__(self, log_key, log_epoch=None):
        self.log_key = log_key
        self.log_epoch = log_epoch
        self.metrics_hub = MetricsHub.get_val_metrics_hub()

        self.results_dir = None
        self.fold = None
        self.exp_name = None
        self.result_file = None
        self.df = None

    def before_train(self, runner) -> None:
        cfg = runner.cfg
        self.fold = cfg.fold
        self.results_dir = cfg.results_dir
        self.fold = cfg.fold
        self.exp_name = cfg.exp_name
        self.result_file = os.path.join(self.results_dir, f"{self.log_key.replace('/', '_')}_all_methods.csv")

        if exists(self.result_file):
            self.df = pd.read_csv(self.result_file)
        else:
            self.df = pd.DataFrame()

    def match_epoch(self, runner):
        if self.log_epoch is None:
            return runner.epoch + 1 == runner.max_epochs
        else:
            return runner.epoch + 1 == self.log_epoch

    def after_val_epoch(self, runner, metrics=None):
        if self.match_epoch(runner):
            try:
                v = self.metrics_hub.get_scalar(self.log_key).current()
            except:
                v = 'not found'

            self.df.loc[self.fold, "fold"] = self.fold
            self.df.loc[self.fold, self.exp_name] = v

    def after_train(self, runner) -> None:
        self.df.to_csv(self.result_file, index=False)
