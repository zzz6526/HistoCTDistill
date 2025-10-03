import torch
from mmengine import MODELS
from torch import nn


@MODELS.register_module()
class SimpleViTKDLoss(nn.Module):
    """PyTorch version of `ViTKD: Practical Guidelines for ViT feature knowledge distillation` """

    def __init__(self, alpha_vitkd, beta_vitkd, mimicking_layers, use_generation_loss=True):
        super().__init__()
        self.alpha_vitkd = alpha_vitkd
        self.beta_vitkd = beta_vitkd
        self.mimicking_layers = mimicking_layers
        self.use_generation_loss = use_generation_loss
        self.mse_fn = nn.MSELoss(reduction='mean')

    def forward(self, outputs, label):
        res_t0, res_t1, res_s, generated = outputs
        ret = dict()

        if res_t0 is not None:  # modality complete
            hidden_feats_t = res_t0['hidden_feats']
            hidden_feats_s = res_s['hidden_feats']

            for i, l in enumerate(self.mimicking_layers):
                ret[f'loss_mse_{l}'] = self.mse_fn(hidden_feats_s[l], hidden_feats_t[l]) * self.alpha_vitkd
            if self.use_generation_loss:
                ret['loss_gen'] = self.mse_fn(generated, hidden_feats_t[-1]) * self.beta_vitkd
        else:
            device = generated.device
            for i, l in enumerate(self.mimicking_layers):
                ret[f'loss_mse_{l}'] = torch.tensor(0., dtype=torch.float32, device=device)
            if self.use_generation_loss:
                ret['loss_gen'] = torch.tensor(0., dtype=torch.float32, device=device)

        return ret
