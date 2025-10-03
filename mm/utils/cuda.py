import random

import numpy as np
import torch
import torch.distributed as dist


def init_device(local_rank):
    device = torch.device(local_rank)
    torch.cuda.set_device(device)
    return device


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def init_dist(local_rank, args):
    if args.dist:
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:8890",
            world_size=args.n_gpus,
            rank=local_rank
        )
        set_random_seed(args.seed)
    init_device(local_rank)
    args.local_rank = local_rank


def gather_data(data, dim=0):
    world_size = dist.get_world_size()
    shape = data.shape
    shape[dim] = shape[dim] * world_size
    gathered = [torch.zeros_like(data, dtype=data.dtype) for i in range(world_size)]
    gathered = torch.tensor(gathered)
    dist.all_gather(gathered, data)
    gathered.reshape(shape)
    return gathered


def to_device(data):
    if isinstance(data, (tuple, list)):
        return [to_device(d) for d in data]
    if isinstance(data, dict):
        return {k: to_device(v) for k, v in data.items()}
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    return data.cuda()


class CudaWrapper(object):
    def __init__(self, dl):
        self.dl = dl

    def __iter__(self):
        for d in self.dl:
            yield to_device(d)

    @property
    def sampler(self):
        return self.dl.sampler

    @property
    def dataset(self):
        return self.dl.dataset

    def __len__(self):
        return len(self.dl)