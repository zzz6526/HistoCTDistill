from typing import Dict, Tuple

import torch
from mmengine.model import BaseModel


class CustomModel(BaseModel):
    def forward(self, inputs, attr: Dict = None, mode='tensor'):
        raise NotImplementedError

    def train_step(self, data, optim_wrapper) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, True)
            losses, outputs = self._run_forward(data, mode='loss')
        parsed_losses, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(parsed_losses)
        return log_vars, outputs

    def val_step(self, data):
        data = self.data_preprocessor(data, False)
        losses, outputs = self._run_forward(data, mode='loss')
        parsed_losses, log_vars = self.parse_losses(losses)
        return log_vars, outputs

