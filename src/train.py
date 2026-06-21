#!/usr/bin/env python3
"""
多框架训练入口 — 支持 PyTorch 和 TensorFlow。

用法:
    # PyTorch (默认)
    python src/train.py --config config/esmm_config.yaml
    python src/train.py --config config/esmm_config.yaml --accelerator gpu --devices 4
    torchrun --nnodes=2 --nproc_per_node=4 src/train.py --config config/esmm_config.yaml

    # TensorFlow
    python src/train.py --config config/esmm_config.yaml --framework tf
    python src/train.py --config config/esmm_config.yaml --framework tf --devices 4
    python src/train.py --config config/esmm_config.yaml --framework tf --precision 16-mixed

    # 列出所有模型 (含 TF)
    python src/train.py --list_models

架构:
    config/        ← 配置单独存放 (框架无关)
    src/models/    ← PyTorch 模型 (注册器模式)
    src/models_tf/ ← TensorFlow 模型 (注册器模式)
    src/framework/ ← Lightning 自动化管理设备
    src/framework_tf.py ← TF 训练框架
    src/data/      ← 数据加载
    src/train.py   ← 统一入口
"""

import argparse
import os
import sys
import warnings
from typing import Any, Dict

import yaml

# 将项目根目录加入 PYTHONPATH
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data import RecDataModule, CvDataModule, NlpDataModule

# DataModule 注册表：扩展新领域时在此添加
DATAMODULE_REGISTRY = {
    "rec": RecDataModule,   # 推荐系统
    "cv":  CvDataModule,    # 计算机视觉
    "nlp": NlpDataModule,   # 自然语言处理
}
from src.framework import ModelLightningModule
from src.framework.callbacks import build_callbacks
from src.models import ModelRegistry
# TF 模型和框架 (惰性导入，仅 --framework tf 时加载)
# from src.models_tf import TfModelRegistry
# from src.framework_tf import run_tf

warnings.filterwarnings("ignore")


def load_config(config_path: str, project_root: str) -> dict:
    """从 YAML 文件加载配置。

    优先按传入路径打开；若文件不存在则尝试相对于 project_root 解析。
    这样无论从哪个目录执行脚本，都能找到配置。
    """
    resolved_path = config_path
    if not os.path.isfile(config_path):
        resolved_path = os.path.join(project_root, config_path)

    with open(resolved_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"[Config] 加载配置: {resolved_path}")
    return config


def set_seed(seed: int):
    """设置随机种子，确保可复现性。"""
    pl.seed_everything(seed, workers=True)
    print(f"[Seed] 随机种子设为 {seed}")


def build_trainer(config: dict) -> "pl.Trainer":
    """根据配置构建 Lightning Trainer。

    Trainer 自动处理:
        - CPU / GPU 选择
        - 单卡 / 多卡 / 多机
        - 混合精度
        - 梯度累积
        - 日志与 checkpoint
    """
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

    train_cfg = config.get("training", config)
    log_cfg = config.get("logging", config)

    # ---------- 设备与策略 ----------
    accelerator = train_cfg.get("accelerator", "auto")
    devices = train_cfg.get("devices", "auto")
    strategy = train_cfg.get("strategy", "auto")
    num_nodes = train_cfg.get("num_nodes", 1)
    precision = train_cfg.get("precision", "32-true")

    # 解析 devices 参数: "auto"/-1 → 使用所有可用设备
    if isinstance(devices, str) and devices.lower() in ("auto", "-1"):
        devices = -1
    elif isinstance(devices, str):
        devices = int(devices)

    # ---------- 日志器 ----------
    log_dir = log_cfg.get("log_dir", "logs")
    exp_name = f"ESMM_{config.get('model', {}).get('name', 'esmm')}"

    loggers = []
    if log_cfg.get("tensorboard", True):
        loggers.append(
            TensorBoardLogger(save_dir=log_dir, name=exp_name, default_hp_metric=False)
        )
    loggers.append(CSVLogger(save_dir=log_dir, name=exp_name))

    # ---------- Callbacks ----------
    callbacks = build_callbacks(config)

    # ---------- Trainer ----------
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        num_nodes=num_nodes,
        precision=precision,
        max_epochs=train_cfg.get("max_epochs", 10),
        accumulate_grad_batches=train_cfg.get("accumulate_grad_batches", 1),
        gradient_clip_val=train_cfg.get("gradient_clip_val", None),
        logger=loggers,
        callbacks=callbacks,
        log_every_n_steps=50,
        deterministic=False,
        enable_progress_bar=True,
    )

    # 打印设备信息
    print(f"\n[Trainer] 设备配置:")
    print(f"  accelerator = {accelerator}")
    print(f"  devices     = {devices}")
    print(f"  strategy    = {strategy}")
    print(f"  num_nodes   = {num_nodes}")
    print(f"  precision   = {precision}")
    if torch.cuda.is_available():
        print(f"  GPU 数量    = {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"    [{i}] {torch.cuda.get_device_name(i)}")
    else:
        print(f"  当前无可用 GPU，将使用 CPU")

    return trainer


def main():
    parser = argparse.ArgumentParser(description="ESMM 训练脚本")
    parser.add_argument(
        "--config",
        type=str,
        default="config/esmm_config.yaml",
        help="配置文件路径 (YAML)",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default=None,
        help='覆盖加速器: "auto", "cpu", "gpu"',
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help='覆盖设备数: "auto", "1", "0,1,2,3"',
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help='覆盖精度: "32-true", "16-mixed", "bf16-mixed"',
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help='覆盖分布式策略: "auto", "ddp", "ddp_spawn"',
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="覆盖 batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="覆盖最大训练轮数",
    )
    parser.add_argument(
        "--list_models",
        action="store_true",
        help="列出所有已注册的模型",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="仅运行测试（需要已有 checkpoint）",
    )
    parser.add_argument(
        "--framework",
        type=str,
        default=None,
        help='训练框架: "torch" (默认) 或 "tf"',
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="checkpoint 路径 (用于恢复训练或测试)",
    )

    args = parser.parse_args()

    # ---------- 加载配置 ----------
    config = load_config(args.config, project_root)

    # 确定框架：CLI > 配置 > 默认 torch
    framework = args.framework or config.get("framework", "torch")
    config["framework"] = framework

    # 命令行参数覆盖配置文件
    if args.accelerator:
        config.setdefault("training", {})["accelerator"] = args.accelerator
    if args.devices:
        config.setdefault("training", {})["devices"] = args.devices
    if args.precision:
        config.setdefault("training", {})["precision"] = args.precision
    if args.strategy:
        config.setdefault("training", {})["strategy"] = args.strategy
    if args.batch_size:
        config.setdefault("data", {})["batch_size"] = args.batch_size
    if args.epochs:
        config.setdefault("training", {})["max_epochs"] = args.epochs

    # ---------- 列出模型 ----------
    if args.list_models:
        print(f"\n已注册的 PyTorch 模型:")
        for name, cls_name in ModelRegistry.list_models().items():
            print(f"  [{name}] → {cls_name}")
        try:
            from src.models_tf import TfModelRegistry
            print(f"\n已注册的 TensorFlow 模型:")
            for name, cls_name in TfModelRegistry.list_models().items():
                print(f"  [{name}] → {cls_name}")
        except ImportError:
            pass
        print(f"\n当前框架: {framework.upper()}")
        print(f"切换框架示例: python src/train.py --config ... --framework tf")
        return

    # ═══════════════════════════════════════════════
    # TensorFlow 训练 (→ framework_tf.py)
    # ═══════════════════════════════════════════════
    if framework == "tf":
        from src.models_tf import TfModelRegistry
        from src.framework_tf import run_tf

        print(f"\n{'='*50}")
        print(f"   🚀 TensorFlow 训练模式")
        print(f"{'='*50}")

        print(f"\n[TF] 已注册模型: {TfModelRegistry.list_models()}")
        run_tf(config)
        print(f"\n[Done] TF 训练完成！")
        return

    # ═══════════════════════════════════════════════
    # PyTorch 训练 (默认)
    # ═══════════════════════════════════════════════
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

    print(f"\n{'='*50}")
    print(f"   🔥 PyTorch Lightning 训练模式")
    print(f"{'='*50}")

    # ---------- 设置随机种子 ----------
    set_seed(config.get("seed", 42))

    # ---------- 数据模块 ----------
    print("\n[Data] 初始化数据模块...")
    datamodule_name = config.get("data", {}).get("module", "rec")
    dm_class = DATAMODULE_REGISTRY.get(datamodule_name)
    if dm_class is None:
        raise KeyError(
            f"未知的 DataModule: '{datamodule_name}'。"
            f"可用选项: {list(DATAMODULE_REGISTRY.keys())}"
        )
    print(f"  使用 DataModule: {datamodule_name} → {dm_class.__name__}")
    datamodule = dm_class(config)

    # ---------- 构建模型 ----------
    model_name = config.get("model", {}).get("name", "esmm")
    print(f"\n[Model] 构建模型: {model_name}")
    print(f"  已注册模型: {ModelRegistry.list_models()}")

    model = ModelRegistry.build_model(model_name, config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    # ---------- Lightning Module ----------
    lightning_module = ModelLightningModule(config, model=model)

    # ---------- Trainer ----------
    trainer = build_trainer(config)

    # ---------- 训练 / 测试 ----------
    if args.test:
        if args.ckpt_path is None:
            print("[Error] 测试模式需要指定 --ckpt_path")
            sys.exit(1)
        print("\n[Test] 开始测试...")
        trainer.test(lightning_module, datamodule=datamodule, ckpt_path=args.ckpt_path)
    else:
        print("\n[Train] 开始训练...")
        trainer.fit(
            lightning_module,
            datamodule=datamodule,
            ckpt_path=args.ckpt_path,
        )

        print("\n[Test] 最佳 checkpoint 测试...")
        if trainer.checkpoint_callback and trainer.checkpoint_callback.best_model_path:
            trainer.test(
                lightning_module,
                datamodule=datamodule,
                ckpt_path=trainer.checkpoint_callback.best_model_path,
            )

    print("\n[Done] 全部完成！")


if __name__ == "__main__":
    main()
