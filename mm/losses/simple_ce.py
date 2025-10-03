import torch
import torch.nn.functional as F
from mmengine import MODELS
from torch import nn


@MODELS.register_module()
class SimpleCELoss(nn.Module):
    def __init__(self, ce_weight):
        super().__init__()
        self.ce_weight = ce_weight

    def forward(self, outputs, label):
        res_t0, res_t1, res_s, _ = outputs
        if res_t0 is not None:
            logit_t0 = res_t0['logit']
            t0_ce_loss = F.cross_entropy(logit_t0, label) * self.ce_weight
        else:
            t0_ce_loss = torch.tensor(0.0, device=label.device)

        logit_t1 = res_t1['logit']
        t1_ce_loss = F.cross_entropy(logit_t1, label) * self.ce_weight

        logit_s = res_s['logit']
        s_ce_loss = F.cross_entropy(logit_s, label) * self.ce_weight

        return dict(t0_ce_loss=t0_ce_loss, t1_ce_loss=t1_ce_loss, s_ce_loss=s_ce_loss)
