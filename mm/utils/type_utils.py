from typing import Union, Any

import numpy as np
import torch
from matplotlib import pyplot as plt


def is_scalar(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.size == 1
    elif isinstance(value, (int, float, np.number)):
        return True
    elif isinstance(value, torch.Tensor):
        return value.numel() == 1
    return False


def get_scalar(value: Union['torch.Tensor', np.ndarray, np.number, int, float], ) -> Union[int, float]:
    if isinstance(value, (np.ndarray, np.number)):
        assert value.size == 1
        value = value.item()
    elif isinstance(value, (int, float)):
        value = value
    else:
        assert hasattr(value, 'numel') and value.numel() == 1
        value = value.item()
    return value


def plt_to_numpy(fig):
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    return image


def get_figure(fig) -> np.ndarray:
    if isinstance(fig, np.ndarray):
        return fig
    if isinstance(fig, plt.Figure):
        ret = plt_to_numpy(fig)
        plt.close(fig)
        return ret
    else:
        raise ValueError('Unsupported figure type: {}'.format(type(fig)))


def is_figure(fig) -> bool:
    if isinstance(fig, np.ndarray):
        return len(fig.shape) == 3 and fig.shape[-1] == 3
    if isinstance(fig, plt.Figure):
        return True
    return False
