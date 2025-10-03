n_folds = 5  # cross validaton

# results are saved in results_dir + exp_name
results_dir = '/user/results/'
exp_name = "default"

dataset = dict(
    train_datasets=[
        dict(data_root_dir='/user/nac_yunnan_processed/'),
        dict(data_root_dir='/user/nac_sichuan_processed/'),
    ],
    outer_val_datasets=[
        dict(data_root_dir='/user/nac_shanxi_processed/'),
        dict(data_root_dir='/user/nac_henan_processed/'),
        dict(data_root_dir='/user/nac_shanghai_processed/'),
    ],
    only_ct_lr=1e-4,
    freeze_t_backbone=False,
    freeze_encoder=False,
    freeze_s_backbone=False,
    freeze_generator=False,
    complete_epochs=30,
    only_ct_epochs=50,

    radiomics_group=[["shape"], ["firstorder"], ["original"], ["log"], ["wavelet"]],
    weight_sample=False
)

n_classes = 2

model = dict(
    type="Distiller",
    share_encoder=False,
    ct_feat_sizes=[14, 252, 68, 340, 544, 512],
    n_classes=n_classes,
    dropout=0.25,
    generator_cfg=dict(
        mask_ratio=0.2,
    ),

    # loss function
    losses_cfg=[
        dict(type="SimpleViTKDLoss",
             alpha_vitkd=0.05,  # mimicking weight
             beta_vitkd=0.002,  # generation weight
             mimicking_layers=[1],
             use_generation_loss=True,  # generation loss
             ),
        dict(
            type="SimpleCELoss",
            ce_weight=1,
        ),
        dict(
            type="SimpleNKDLoss",
            temp=1.0,  # temperature
            gamma=1.0,  # weight
        ),
    ],
)

optim_wrapper = dict(
    optimizer=dict(
        type='Adam',
        lr=1e-4,
        weight_decay=1e-5,
    ),
    accumulative_counts=4
)

train_cfg = dict(
    type="StageTrainLoop",
    val_begin=1,
    val_interval=1
)

val_cfg = dict(type='CustomValLoop')

# hooks configuration
custom_hooks = [
    dict(type='LogMetrics', log_keys=['inner_val/student_acc', 'inner_val/teacher0_acc', 'inner_val/teacher1_acc']),
    dict(type='LogMetricsCrossMethods', log_key='inner_val/student_acc')
]

randomness = dict(seed=2680)

visualizer = dict(type='Visualizer', vis_backends=[dict(type='TensorboardVisBackend')])

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=20),
    logger=dict(type='CustomLoggerHook'),
    runtime_info=dict(type="CustomRuntimeInfoHook"),
)

train_evaluator = [
    dict(type="DistillerAccurate", n_classes=n_classes, prefix='train', log_cohort="all"),
    dict(type='LossLogger', prefix='train', log_cohort='all'),
    dict(type='ROC_AUC_Score', log_cohort='all', prefix='train'),
    dict(type='ConfusionMatrix', prefix='train', n_classes=n_classes, log_cohort='all')
]

val_evaluator = [
    dict(type="DistillerAccurate", n_classes=n_classes, prefix='inner_val', log_cohort=['yunnan', 'sichuan']),
    dict(type='LossLogger', prefix='inner_val', log_cohort=['yunnan', 'sichuan']),
    dict(type='ROC_AUC_Score', prefix='inner_val', log_cohort=['yunnan', 'sichuan']),
    dict(type='ConfusionMatrix', prefix='inner_val', n_classes=n_classes, log_cohort=['yunnan', 'sichuan']),
    dict(type="DistillerAccurate", n_classes=n_classes, prefix='shanxi_val', log_cohort=['shanxi']),
    dict(type="DistillerAccurate", n_classes=n_classes, prefix='henan_val', log_cohort=['henan']),
    dict(type="DistillerAccurate", n_classes=n_classes, prefix='shanghai_val', log_cohort=['shanghai']),
    dict(type='ROC_AUC_Score', prefix='shanxi_val', log_cohort=['shanxi'], log_figure=False),
    dict(type='ROC_AUC_Score', prefix='henan_val', log_cohort=['henan'], log_figure=False),
    dict(type='ROC_AUC_Score', prefix='shanghai_val', log_cohort=['shanghai'], log_figure=False),

]
