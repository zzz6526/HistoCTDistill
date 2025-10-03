from typing import Optional, Sequence

from mmengine import HOOKS
from mmengine.hooks import RuntimeInfoHook
from mmengine.hooks.hook import DATA_BATCH


@HOOKS.register_module()
class CustomRuntimeInfoHook(RuntimeInfoHook):
    def after_val_epoch(self, runner, metrics=None) -> None:
        pass

    def after_test_epoch(self, runner, metrics=None) -> None:
        pass
