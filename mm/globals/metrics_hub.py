import copy
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
from mmengine import HistoryBuffer
from mmengine.utils import ManagerMixin

from mm.utils import get_scalar

import torch

from mm.utils.type_utils import get_figure


class MetricsHub(ManagerMixin):

    def __init__(self, name: str):
        super().__init__(name)
        self._log_scalars = OrderedDict()
        self._log_figures = OrderedDict()
        self.name = name

    @classmethod
    def get_train_metrics_hub(cls) -> 'MetricsHub':
        return cls.get_instance('train')

    @classmethod
    def get_val_metrics_hub(cls) -> 'MetricsHub':
        return cls.get_instance('val')

    @classmethod
    def get_metrics_hub(cls, mode):
        if mode == 'train':
            return cls.get_train_metrics_hub()
        elif mode == 'val':
            return cls.get_val_metrics_hub()
        else:
            raise KeyError()

    def update_scalar(self, key: str, value: Union[int, float, np.ndarray, 'torch.Tensor'], ) -> None:
        checked_value = get_scalar(value)
        if key in self._log_scalars:
            self._log_scalars[key].update(checked_value, 1)
        else:
            self._log_scalars[key] = HistoryBuffer([checked_value], [1])

    def update_figure(self, key: str, figure: Any) -> None:
        self._log_figures[key] = get_figure(figure)

    def get_log_str(self):
        log_items = list()
        for name, history_buffer in self._log_scalars.items():
            val = history_buffer.current()
            if isinstance(val, float):
                val = f'{val:.4f}'
            log_items.append(f'{name}: {val}')
        return ' '.join(log_items)

    def clear(self):
        self._log_scalars.clear()
        self._log_figures.clear()

    @property
    def log_scalars(self) -> OrderedDict:
        return self._log_scalars

    @property
    def log_figures(self) -> OrderedDict:
        return self._log_figures

    def get_scalar(self, key: str) -> HistoryBuffer:
        if key not in self.log_scalars:
            raise KeyError(f'{key} is not found')
        return self.log_scalars[key]
