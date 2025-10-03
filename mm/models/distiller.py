import torch
from mmengine import MODELS
from torch import nn

from mm.models.simple_mcat import SimpleMCAT
from mm.models.simple_ct_net import SimpleCTNet
from mm.models.base_blocks import SNN_Block, Generator
from mm.models.custom_model import CustomModel


def build_ct_encoder(ct_feat_sizes, dropout):
    # to build larger encoder, model size [1024, 1024, 1024, 256] can be used
    ct_encoder = [
        nn.Sequential(
            SNN_Block(dim1=size, dim2=256, dropout=dropout),
            SNN_Block(dim1=256, dim2=256, dropout=dropout)
        )
        for size in ct_feat_sizes
    ]
    return nn.ModuleList(ct_encoder)


@MODELS.register_module()
class Distiller(CustomModel):
    def __init__(self, share_encoder, ct_feat_sizes, n_classes, dropout, generator_cfg, losses_cfg):
        super().__init__()
        self.teacher = SimpleMCAT(n_classes, dropout)
        self.student = SimpleCTNet(n_classes, dropout)

        self.losses = nn.ModuleList()
        for loss_cfg in losses_cfg:
            self.losses.append(MODELS.build(loss_cfg))

        # to build larger encoder, model size [1024, 512, 384] can be used
        self.he_encoder = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout)
        )
        if share_encoder:
            shared_encoder = build_ct_encoder(ct_feat_sizes, dropout)
            self.ct_encoder_t = shared_encoder
            self.ct_encoder_s = shared_encoder
        else:
            self.ct_encoder_t = build_ct_encoder(ct_feat_sizes, dropout)
            self.ct_encoder_s = build_ct_encoder(ct_feat_sizes, dropout)

        self.generator = Generator(**generator_cfg)

    def student_forward(self, ct_feats):
        ct_bag = torch.stack([self.ct_encoder_s[idx](feat.unsqueeze(0)) for idx, feat in enumerate(ct_feats)])
        return self.student(ct_bag)

    def teacher_forward(self, ct_feats, he_bag, generated=None):
        if ct_feats is not None and he_bag is not None:
            ct_bag = torch.stack([self.ct_encoder_t[idx](feat.unsqueeze(0)) for idx, feat in enumerate(ct_feats)])
            he_bag = self.he_encoder(he_bag).unsqueeze(1)
            res_0 = self.teacher(ct_bag=ct_bag, he_bag=he_bag, mode='multi_modal')
        else:
            res_0 = None

        res_1 = self.teacher(generated=generated, mode='generated')
        return res_0, res_1

    def forward(self, inputs, attrs=None, mode="predict"):
        ct_feats = inputs['ct_feats']
        he_bag = inputs['he_bag']
        label = inputs['label']

        res_s = self.student_forward(ct_feats)
        generated = self.generator(res_s['hidden_feats'][-1])
        res_0, res_1 = self.teacher_forward(ct_feats, he_bag, generated)

        outputs = (res_0, res_1, res_s, generated)
        if mode == "loss":
            losses = self.loss(outputs, label)
            return losses, outputs
        elif mode == "predict":
            return outputs

    def loss(self, outputs, label):
        loss_dict = dict()
        for loss in self.losses:
            tmp = loss(outputs, label)
            loss_dict.update(tmp)
        return loss_dict
