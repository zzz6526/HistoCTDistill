from typing import Any

import torch
from mmengine import LOOPS
from mmengine.evaluator import Evaluator
from mmengine.runner import BaseLoop
from sympy.physics.quantum.matrixutils import np

from mm.globals import MetricsHub
from mm.loops.loop_utils import update_metrics
from mm.utils import is_scalar


@LOOPS.register_module()
class StageTrainLoop(BaseLoop):
    def __init__(self, runner, dataloader, val_begin, val_interval) -> None:
        super().__init__(runner, dataloader)
        self.evaluator = runner.build_evaluator(runner.cfg.train_evaluator)

        self._epoch = 0
        self._iter = 0

        self.val_begin = val_begin
        self.val_interval = val_interval
        # This attribute will be updated by `EarlyStoppingHook`
        # when it is enabled.
        self.stop_training = False

    @property
    def max_epochs(self):
        """int: Total epochs to train model."""
        return self.dataloader.max_epochs

    @property
    def max_iters(self):
        """int: Total iterations to train model."""
        return self.dataloader.max_iters

    @property
    def epoch(self):
        """int: Current epoch."""
        return self._epoch

    @property
    def iter(self):
        """int: Current iteration."""
        return self._iter

    def run(self):
        """Launch training."""
        self.runner.call_hook('before_train')

        while self._epoch < self.max_epochs and not self.stop_training:
            self.run_epoch()

            if (self.runner.val_loop is not None
                    and self._epoch >= self.val_begin
                    and self._epoch % self.val_interval == 0):
                self.runner.val_loop.run()

        self.runner.call_hook('after_train')
        return self.runner.model

    def run_epoch(self) -> None:
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()
        for idx, data_batch in enumerate(self.dataloader):
            self.run_iter(idx, data_batch)

        metrics = self.evaluator.evaluate(len(self.dataloader.dataset))
        update_metrics(metrics, 'train')

        self.runner.call_hook('after_train_epoch')
        self._epoch += 1
        if self._epoch == self.dataloader.switch_epochs:
            self.dataloader.next_stage(self.runner)

    def run_iter(self, idx, data_batch) -> None:
        self.runner.call_hook(
            'before_train_iter', batch_idx=idx, data_batch=data_batch)

        log_vars, outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper)

        self.evaluator.process(data_samples=(log_vars, outputs), data_batch=data_batch)

        self.runner.call_hook(
            'after_train_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=log_vars)
        self._iter += 1
