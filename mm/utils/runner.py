import copy

from mmengine.runner import Runner


def build_runner(cfg, train_loader, val_loader=None, test_loader=None, custom_hooks=None):
    cfg = copy.deepcopy(cfg)
    _custom_hooks = [hook for hook in cfg.get('custom_hooks', [])]
    if custom_hooks is not None:
        for hook in custom_hooks:
            _custom_hooks.append(hook)

    runner = Runner(
        model=cfg['model'],
        work_dir=cfg['work_dir'],
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        test_dataloader=test_loader,
        train_cfg=cfg.get('train_cfg'),
        val_cfg=cfg.get('val_cfg'),
        test_cfg=cfg.get('test_cfg'),
        auto_scale_lr=cfg.get('auto_scale_lr'),
        optim_wrapper=cfg.get('optim_wrapper'),
        param_scheduler=cfg.get('param_scheduler'),
        val_evaluator=cfg.get('val_evaluator'),
        test_evaluator=cfg.get('test_evaluator'),
        default_hooks=cfg.get('default_hooks'),
        custom_hooks=_custom_hooks,
        data_preprocessor=cfg.get('data_preprocessor'),
        load_from=cfg.get('load_from'),
        resume=cfg.get('resume', False),
        launcher=cfg.get('launcher', 'none'),
        env_cfg=cfg.get('env_cfg', dict(dist_cfg=dict(backend='nccl'))),
        log_processor=cfg.get('log_processor'),
        log_level=cfg.get('log_level', 'INFO'),
        visualizer=cfg.get('visualizer'),
        default_scope=cfg.get('default_scope', 'mmengine'),
        randomness=cfg.get('randomness', dict(seed=None)),
        experiment_name=cfg.get('experiment_name'),
        cfg=cfg,
    )
    return runner
