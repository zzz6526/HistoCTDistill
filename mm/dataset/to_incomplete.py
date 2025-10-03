class ToIncomplete:
    def __init__(self, cfg):
        self.lr = cfg.dataset.only_ct_lr
        self.freeze_t_backbone = cfg.dataset.freeze_t_backbone
        self.freeze_encoder = cfg.dataset.freeze_encoder
        self.freeze_s_backbone = cfg.dataset.freeze_s_backbone
        self.freeze_generator = cfg.dataset.freeze_generator

    def __call__(self, runner) -> None:
        optim_wrapper = runner.optim_wrapper
        for param_group in optim_wrapper.param_groups:
            param_group["lr"] = self.lr

        model = runner.model
        if self.freeze_encoder:
            for name, param in model.named_parameters():
                if 'ct_encoder' in name or 'he_encoder' in name:
                    param.requires_grad_(False)
        if self.freeze_t_backbone:
            for name, param in model.named_parameters():
                if 'teacher' in name and 'classifier' not in name and 'aggregator' not in name:
                    param.requires_grad_(False)
        if self.freeze_s_backbone:
            for name, param in model.named_parameters():
                if 'student' in name and 'classifier' not in name and 'aggregator' not in name:
                    param.requires_grad_(False)
        if self.freeze_encoder:
            for name, param in model.named_parameters():
                if 'generator' in name:
                    param.requires_grad_(False)