import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine import MODELS

from mm.models.base_blocks import SNN_Block, TransformerEncoder, Attn_Net_Gated, Generator, Aggregator


@MODELS.register_module()
class SimpleCTNet(nn.Module):

    def __init__(self, n_classes=2, dropout=0.25, ):
        super().__init__()
        self.n_classes = n_classes

        l = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=512, dropout=dropout
        )
        self.self_attn = nn.TransformerEncoder(l, num_layers=1)

        self.transformer_encoder = TransformerEncoder(embed_dim=256, fc_dim=512, n_heads=8, n_layers=2, dropout=dropout)

        self.aggregator = Aggregator(256, dropout)

        # Classifier
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, ct_bag):
        feat_bag = self.self_attn(ct_bag)
        feat_bag, hidden_feats = self.transformer_encoder(feat_bag)  # list of tensor with shape (6, 1, 256)
        feat_bag = feat_bag.squeeze(dim=1)  # (6, 256)

        # aggregating
        feat = self.aggregator(feat_bag)  # (1, 256)

        logit = self.classifier(feat)  # (1, n_classes)
        prob = F.softmax(logit, dim=-1)
        Y_hat = torch.argmax(logit, dim=-1)

        return dict(
            logit=logit,
            prob=prob,
            Y_hat=Y_hat,
            hidden_feats=hidden_feats
        )
