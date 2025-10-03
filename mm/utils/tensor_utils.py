from typing import Sequence

import mmengine
import numpy as np
import torch


def to_tensor(value):
    """Convert value to torch.Tensor."""
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    elif isinstance(value, Sequence) and not mmengine.is_str(value):
        value = torch.tensor(value)
    elif not isinstance(value, torch.Tensor):
        raise TypeError(f'{type(value)} is not an available argument.')
    return value


def expand(inputs, dim, sizes):
    n_dim = len(sizes)
    _sizes = []
    for i, size in enumerate(sizes):
        if i < dim:
            inputs = inputs.unsqueeze(0)
            _sizes.append(size)
        elif i == dim:
            _sizes.append(1)
        else:
            inputs = inputs.unsqueeze(-1)
            _sizes.append(size)
    inputs = inputs.repeat(*_sizes)
    return inputs


def gather(inputs, dim, ids):
    ids = expand(ids, dim, inputs.size())
    return torch.gather(inputs, dim, ids)


def restore(inputs, dim, ids):
    ids = torch.argsort(ids, dim=0)
    ids = expand(ids, dim, inputs.size())
    return torch.gather(inputs, dim, ids)
