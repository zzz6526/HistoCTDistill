import torch
import torch.nn.functional as F
from mmengine import MODELS
from torch import nn


@MODELS.register_module()
class ConsistentLoss(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, outputs, label):
        res_0, res_1, res_s, generated = outputs

        if res_0 is None:
            consistent_loss = torch.tensor(0.0, device=generated.device)
        else:
            consistent_loss = F.mse_loss(res_0['logit'], res_1['logit'], reduction='mean') * self.weight

        return {'consistent_loss': consistent_loss}