from torch import nn
import torch
from torch.nn import TransformerEncoderLayer
from torch.nn import functional as F


def SNN_Block(dim1, dim2, dropout=0.25):
    r"""
    Multilayer Reception Block w/ Self-Normalization (Linear + ELU + Alpha Dropout)

    args:
        dim1 (int): Dimension of input features
        dim2 (int): Dimension of output features
        dropout (float): Dropout rate
    """
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(dim1, dim2),
        nn.ELU(),
        nn.AlphaDropout(p=dropout, inplace=False))


class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256, dropout=None, n_classes=1):
        r"""
        Attention Network with Sigmoid Gating (3 fc layers)

        args:
            L (int): input feature dimension
            D (int): hidden layer dimension
            dropout (bool): whether to apply dropout (p = 0.25)
            n_classes (int): number of classes
        """
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [nn.Linear(L, D), nn.Tanh()]

        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout is not None:
            self.attention_a.append(nn.Dropout(dropout))
            self.attention_b.append(nn.Dropout(dropout))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)  # (seq, batch, D)
        b = self.attention_b(x)  # (seq, batch, D)
        A = a.mul(b)  # (seq, batch, D)
        A = self.attention_c(A)  # (seq, batch, n_classes)
        return A, x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, fc_dim, n_heads, n_layers, dropout):
        super().__init__()
        self.n_layers = n_layers
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            self.layers.append(
                TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=fc_dim, dropout=dropout)
            )

    def forward(self, x):
        hidden_feats = [x]
        for i, layer in enumerate(self.layers):
            x = layer(x)
            hidden_feats.append(x)

        return x, hidden_feats


class Aggregator(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.attn_head = Attn_Net_Gated(L=dim, D=dim, dropout=dropout, n_classes=1)
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, feat_bag):
        weights, feat_bag = self.attn_head(feat_bag)  # (6, 1), (6, 256)
        weights = weights.permute(1, 0)  # (1, 6)
        weights = F.softmax(weights, dim=-1)
        feat = torch.mm(weights, feat_bag)  # (1, 256)
        feat = self.fc(feat)
        return feat


class Generator(nn.Module):
    def __init__(self, mask_ratio=0.2):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 256))
        self.generator = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256)
        )

    def forward(self, hidden_feat):
        if self.training:
            hidden_feat = self.random_masking(hidden_feat)

        return self.generator(hidden_feat)  # (6, 1, dim)

    def random_masking(self, x):
        x = x.permute(1, 0, 2)  # (bsz, seq, dim)
        bsz, seq, dim = x.shape
        n_keep = int(seq * (1 - self.mask_ratio))

        noise = torch.rand(bsz, seq, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :n_keep]
        x_keep = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, dim))  # (bsz, n_keep, dim)

        mask_tokens = self.mask_token.repeat(bsz, seq - n_keep, 1)
        masked = torch.cat([x_keep, mask_tokens], dim=1)
        masked = torch.gather(masked, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, dim))
        masked = masked.permute(1, 0, 2)

        return masked


class GatedConv1d(nn.Module):
    def __init__(self, dim, expand=2, act='gelu', dropout=0.25):
        super().__init__()
        self.dim = dim
        self.expand = expand
        self.norm = nn.LayerNorm(256)

        self.hidden_dim = self.dim * self.expand

        self.fc1 = nn.Linear(dim, self.hidden_dim * 2)
        if act == 'sigmoid':
            self.act = nn.Sigmoid()
        elif act == 'gelu':
            self.act = nn.GELU()
        else:
            raise ValueError('Invalid activation function')

        self.conv = nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.fc2 = nn.Linear(self.hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (6, 1, 256)
        :param x:
        :return:
        """
        shortcut = x
        x = x.permute(1, 0, 2)  # (1, 6, 256)
        x = self.norm(x)
        x1, x2 = torch.chunk(self.fc1(x), 2, dim=-1)
        x1 = x1.permute(0, 2, 1)  # (1, 512, 6)
        x1 = self.conv(x1)  # (1, 512, 6)
        x1 = x1.permute(0, 2, 1)  # (1, 6, 512)

        x = self.fc2(self.act(x2) * x1)  # (1, 6, 256)
        x = self.dropout(x)
        x = x.permute(1, 0, 2)  # (6, 1, 256)
        x = x + shortcut
        return x



