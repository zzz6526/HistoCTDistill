from torch.utils.data import DataLoader


class StageLoader:
    def __init__(self, *loader_list):
        self.loader_list = []
        self._max_epochs = 0
        self._max_iters = 0
        for loader_related in loader_list:
            self.check_loader_related(loader_related)
            loader, epoch, fn = loader_related
            self._max_epochs += epoch
            self._max_iters += len(loader) * epoch
            self.loader_list.append((loader, self._max_epochs, fn))

        self._inner_iter = 0
        self._cur_idx = 0

    def __iter__(self):
        return iter(self.cur_dataloader)

    def __len__(self):
        return len(self.cur_dataloader)

    def next_stage(self, runner):
        switch_fn = self.loader_list[self._cur_idx][-1]
        if switch_fn is not None:
            switch_fn(runner)
        self._cur_idx += 1

    @property
    def max_epochs(self):
        return self._max_epochs

    @property
    def max_iters(self):
        return self._max_iters

    @property
    def cur_dataloader(self):
        return self.loader_list[self._cur_idx][0]

    @property
    def switch_epochs(self):
        return self.loader_list[self._cur_idx][1]

    @property
    def dataset(self):
        return self.cur_dataloader.dataset

    @staticmethod
    def check_loader_related(loader_related):
        assert isinstance(loader_related, (tuple, list))
        assert len(loader_related) == 3
        loader, epoch, switch_fn = loader_related
        assert isinstance(loader, DataLoader)
        assert isinstance(epoch, int)
        assert switch_fn is None or callable(switch_fn)
