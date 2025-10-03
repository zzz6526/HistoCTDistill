from collections import OrderedDict
from typing import Optional, Union

from mmengine.hooks import LoggerHook
from mmengine.registry import HOOKS

from mm.globals import MetricsHub

DATA_BATCH = Optional[Union[dict, tuple, list]]


@HOOKS.register_module()
class CustomLoggerHook(LoggerHook):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_metrics_hub = MetricsHub.get_train_metrics_hub()
        self.val_metrics_hub = MetricsHub.get_val_metrics_hub()

    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch: DATA_BATCH = None,
                         outputs: Optional[dict] = None) -> None:

        if self.every_n_inner_iters(batch_idx, self.interval):
            tag, log_str = runner.log_processor.get_log_after_iter(
                runner, batch_idx, 'train')
        elif (self.end_of_epoch(runner.train_dataloader, batch_idx)
              and (not self.ignore_last
                   or len(runner.train_dataloader) <= self.interval)):
            tag, log_str = runner.log_processor.get_log_after_iter(
                runner, batch_idx, 'train')
        else:
            return
        runner.logger.info(log_str)

    def after_train_epoch(self, runner) -> None:
        # Add loss and lr to visualizer
        log_scalars = runner.message_hub.log_scalars
        tag = OrderedDict()
        for prefix_key, log_buffer in log_scalars.items():
            if prefix_key.startswith("train"):
                key = prefix_key[6:]
                tag[key] = log_buffer
        step = runner.epoch
        for key, log_buffer in tag.items():
            if "lr" in key:
                runner.visualizer.add_scalar(
                    f"lr/{key}", log_buffer.mean(len(runner.train_dataloader)),
                    step=step + 1, file_path=self.json_log_path)

        # Add train metrics to visualizer
        metrics = self.train_metrics_hub.log_scalars
        for key, log_buffer in metrics.items():
            runner.visualizer.add_scalar(
                key, log_buffer.current(), step=step + 1, file_path=self.json_log_path)

        figures = self.train_metrics_hub.log_figures
        for key, figure in figures.items():
            runner.visualizer.add_image(
                name=key, image=figure, step=step + 1)

    def after_val_epoch(self, runner, metrics=None) -> None:
        tag, log_str = runner.log_processor.get_log_after_epoch(
            runner, len(runner.val_dataloader), 'val')
        log_str += ' ' + self.val_metrics_hub.get_log_str()
        runner.logger.info(log_str)

        step = runner.epoch
        for key, log_buffer in self.val_metrics_hub.log_scalars.items():
            runner.visualizer.add_scalar(
                key, log_buffer.current(), step=step + 1, file_path=self.json_log_path)

        figures = self.val_metrics_hub.log_figures
        for key, figure in figures.items():
            runner.visualizer.add_image(
                name=key, image=figure, step=step + 1)

    def after_train(self, runner) -> None:
        self.val_metrics_hub.clear()
        self.train_metrics_hub.clear()
