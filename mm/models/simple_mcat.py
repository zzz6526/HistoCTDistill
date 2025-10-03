import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine import MODELS
from torch.nn import MultiheadAttention

from mm.models.base_blocks import SNN_Block, Attn_Net_Gated, TransformerEncoder, Aggregator
from mm.utils import gather, restore


@MODELS.register_module()
class SimpleMCAT(nn.Module):

    def __init__(self, n_classes=2, dropout=0.25):
        super().__init__()
        # Multihead Attention
        self.coattn = MultiheadAttention(embed_dim=256, num_heads=1, dropout=dropout)

        # Fusion Layer
        self.fusion = nn.Sequential(
            nn.Linear(256 * 2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )

        # Transformer(self_attention + MLP) + Attention Head
        self.transformer_encoder = TransformerEncoder(embed_dim=256, fc_dim=512, n_heads=8, n_layers=2, dropout=dropout)
        self.aggregator = Aggregator(256, dropout)

        # Classifier
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, mode, ct_bag=None, he_bag=None, generated=None):
        if mode == 'multi_modal':
            attn_feat_bag, _ = self.coattn(ct_bag, he_bag, he_bag)
            feat_bag = torch.concat((attn_feat_bag, ct_bag), dim=-1)
            hidden_feat = self.fusion(feat_bag)
            feat_bag, hidden_feats = self.transformer_encoder(hidden_feat)
        elif mode == 'generated':
            feat_bag = generated
            hidden_feats = None
        else:
            raise NotImplementedError

        feat_bag = feat_bag.squeeze(1)
        feat = self.aggregator(feat_bag)  # (1, 256)

        logit = self.classifier(feat)
        prob = F.softmax(logit, dim=-1)
        Y_hat = torch.argmax(logit, dim=-1)

        return dict(
            logit=logit,
            prob=prob,
            Y_hat=Y_hat,
            hidden_feats=hidden_feats,
        )
