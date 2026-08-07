"""
消融实验公共逻辑（Table 5）。

模块 ↔ 代码开关：
  AGFF (Attention-Guided Feature Fusion)  <->  use_content_preserve  (GlobalContentPreserveModule)
  GACE (Global-Aligned Crop Evaluator)    <->  use_partition_aware   (PartitionAwareModule)

完整 GAFIC = AGFF + GACE = use_content_preserve=True + use_partition_aware=True

dataset:
  'GAICD' -> config_GAICD + train_on_GAICD（SRCC / Acc5 / Acc10）
  'CPC'   -> config_CPC   + train_on_CPC  （FCDB/FLMS 的 IoU / Disp）
"""
import os
import shutil

from gafic_model import HumanCentricCroppingModel


def _get_cfg(dataset):
    dataset = dataset.upper()
    if dataset == 'GAICD':
        from config_GAICD import cfg
    elif dataset == 'CPC':
        from config_CPC import cfg
    else:
        raise ValueError('dataset must be GAICD or CPC, got {}'.format(dataset))
    return cfg


def setup_ablation(use_agff, use_gace, tag, dataset='GAICD'):
    """覆盖模块开关，并重建实验目录名，避免沿用 import 时的默认 prefix。"""
    cfg = _get_cfg(dataset)
    cfg.use_content_preserve = bool(use_agff)   # AGFF
    cfg.use_partition_aware = bool(use_gace)    # GACE

    prefix = '{}_{}'.format(dataset.upper(), tag)
    if cfg.use_partition_aware:
        prefix += '_PA'
    if cfg.use_content_preserve:
        prefix += '_CP'
        if cfg.content_preserve_type != 'gcn':
            prefix += '-{}'.format(cfg.content_preserve_type)

    cfg.prefix = prefix
    cfg.exp_root = os.path.join(os.getcwd(), './experiments')
    cfg.exp_name = prefix
    cfg.exp_path = os.path.join(cfg.exp_root, prefix)
    while os.path.exists(cfg.exp_path):
        index = os.path.basename(cfg.exp_path).split(prefix)[-1].split('repeat')[-1]
        try:
            index = int(index) + 1
        except Exception:
            index = 1
        cfg.exp_name = prefix + ('_repeat{}'.format(index))
        cfg.exp_path = os.path.join(cfg.exp_root, cfg.exp_name)

    cfg.checkpoint_dir = os.path.join(cfg.exp_path, 'checkpoints')
    cfg.log_dir = os.path.join(cfg.exp_path, 'logs')

    print('===== Ablation config =====')
    print('  dataset:', dataset.upper())
    print('  tag:', tag)
    print('  AGFF (use_content_preserve):', cfg.use_content_preserve)
    print('  GACE (use_partition_aware):', cfg.use_partition_aware)
    print('  content_preserve_type:', cfg.content_preserve_type)
    print('  exp_path:', cfg.exp_path)
    return cfg


def run_training(dataset='GAICD'):
    """在已设置好 cfg 后启动训练。"""
    cfg = _get_cfg(dataset)
    dataset = dataset.upper()

    if dataset == 'GAICD':
        from train_on_GAICD import Trainer, device
    else:
        from train_on_CPC import Trainer, device

    cfg.create_path()
    for file in os.listdir('./'):
        if file.endswith('.py'):
            shutil.copy(file, cfg.exp_path)
            print('backup', file)

    net = HumanCentricCroppingModel(loadweights=True, cfg=cfg)
    net = net.to(device)
    trainer = Trainer(net)
    trainer.run()
