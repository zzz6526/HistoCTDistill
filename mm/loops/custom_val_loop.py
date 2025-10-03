from typing import Sequence

import torch
from mmengine import LOOPS
from mmengine.runner import ValLoop, autocast

from mm.loops.loop_utils import update_metrics


@LOOPS.register_module()
class CustomValLoop(ValLoop):
    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict]):
        self.runner.call_hook(
            'before_val_iter', batch_idx=idx, data_batch=data_batch)
        with autocast(enabled=self.fp16):
            log_loss, outputs = self.runner.model.val_step(data_batch)
        self.evaluator.process(data_samples=(log_loss, outputs), data_batch=data_batch)
        self.runner.call_hook(
            'after_val_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)

    def run(self) -> dict:
        metrics = super().run()
        update_metrics(metrics, 'val')
        return metrics
