"""
ModelLightningModule — 模型与 Lightning 框架的桥接层。

模型无关: 适用于任何继承 BaseModel 的推荐模型，
通过 ModelRegistry 动态获取模型类，不硬编码模型名称。

职责:
    1. 持有模型实例并编排训练/验证/测试流程
    2. 配置优化器和学习率调度器
    3. 暴露 Lightning Trainer 所需的 hook 接口
    4. 自动处理 device placement（CPU/GPU 兼容）

通过此模块实现模型代码与训练框架的完全分离:
    - 模型只关心 forward + get_loss
    - 框架只关心训练流程管理
"""

from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.models.registry import ModelRegistry


def _build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """根据配置构建优化器。"""
    optim_name = cfg.get("optimizer", "adam").lower()
    lr = cfg.get("learning_rate", 1e-3)
    wd = cfg.get("weight_decay", 0.0)

    optim_map = {
        "adam": Adam,
        "sgd": SGD,
        "adamw": AdamW,
    }

    optim_cls = optim_map.get(optim_name, Adam)
    return optim_cls(model.parameters(), lr=lr, weight_decay=wd)


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict) -> Optional[object]:
    """根据配置构建学习率调度器。"""
    scheduler_cfg = cfg.get("lr_scheduler", {})
    if not scheduler_cfg:
        return None

    name = scheduler_cfg.get("name", "").lower()

    if name == "reduce_on_plateau":
        return {
            "scheduler": ReduceLROnPlateau(
                optimizer,
                mode="min",
                patience=scheduler_cfg.get("patience", 2),
                factor=scheduler_cfg.get("factor", 0.5),
            ),
            "monitor": scheduler_cfg.get("monitor", "valid_total_loss"),
        }
    elif name == "cosine":
        total_steps = scheduler_cfg.get("total_steps", 10000)
        return {
            "scheduler": CosineAnnealingLR(optimizer, T_max=total_steps),
            "monitor": None,
        }
    return None


class ModelLightningModule(pl.LightningModule):
    """Lightning Module 封装，连接任意推荐模型与 Lightning 训练框架。

    模型无关 — 通过 ModelRegistry + config["model"]["name"]
    自动构建模型实例，不依赖具体的模型实现。

    用法:
        model = ESMM(config)
        lightning_module = ModelLightningModule(config, model=model)
        trainer = pl.Trainer(...)
        trainer.fit(lightning_module, datamodule=datamodule)
    """

    def __init__(self, config: dict, model: Optional[nn.Module] = None):
        super().__init__()
        self.config = config
        self.save_hyperparameters(config)

        # 如果未传入模型实例，则从注册器按名称构建
        if model is not None:
            self.model = model
        else:
            model_name = config.get("model", {}).get("name", "esmm")
            self.model = ModelRegistry.build_model(model_name, config)

        # 用于汇总 epoch 指标
        self._train_step_outputs = []
        self._valid_step_outputs = []
        self._test_step_outputs = []

    # ==================== Forward ====================

    def forward(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.model(x)

    # ==================== Batch 解包 ====================

    def unpack_batch(self, batch) -> tuple:
        """将 DataLoader 返回的 batch 解包为 (features, labels)。

        默认实现兼容推荐系统的 {"features": ..., "labels": ...} 格式。
        NLP/CV 模型可重写此方法以适应自己的数据格式。

        返回:
            features: 传给 model.forward() 的输入
            labels:   传给 model.get_loss() 的标签字典
        """
        if isinstance(batch, dict) and "features" in batch and "labels" in batch:
            return batch["features"], batch["labels"]
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            # CV 常用格式: (images_tensor, labels_tensor)
            x, y = batch
            return x, {"labels": y}
        # NLP 常用格式: {"input_ids": ..., "labels": ...}
        return batch, batch

    # ==================== Training Step ====================

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        features, labels = self.unpack_batch(batch)

        preds = self.model(features)
        losses = self.model.get_loss(preds, labels)

        total_loss = losses["total_loss"]

        # 通用日志：自动记录所有子损失（不硬编码 loss 名称）
        self.log("train_loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        for loss_name, loss_val in losses.items():
            if loss_name != "total_loss":
                self.log(f"train_{loss_name}", loss_val, on_step=True, on_epoch=True)

        # 收集输出用于 epoch 结束计算指标
        self._train_step_outputs.append(
            {"preds": preds, "labels": labels, "loss": total_loss}
        )

        return total_loss

    def on_train_epoch_end(self):
        outputs = self._train_step_outputs
        if not outputs:
            return

        # 合并所有步的预测和标签以计算 epoch 指标
        all_preds = {}
        all_labels = {}

        for key in outputs[0]["preds"]:
            all_preds[key] = torch.cat([o["preds"][key] for o in outputs], dim=0)
        for key in outputs[0]["labels"]:
            all_labels[key] = torch.cat([o["labels"][key] for o in outputs], dim=0)

        metrics = self.model.get_metrics(all_preds, all_labels)
        for metric_name, metric_val in metrics.items():
            self.log(f"train_{metric_name}", metric_val, on_epoch=True, prog_bar=True)

        self._train_step_outputs.clear()

    # ==================== Validation Step ====================

    def validation_step(
        self, batch, batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        features, labels = self.unpack_batch(batch)

        preds = self.model(features)
        losses = self.model.get_loss(preds, labels)

        total_loss = losses["total_loss"]

        self.log("valid_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)
        for loss_name, loss_val in losses.items():
            if loss_name != "total_loss":
                self.log(f"valid_{loss_name}", loss_val, on_step=False, on_epoch=True)

        self._valid_step_outputs.append(
            {"preds": preds, "labels": labels, "loss": total_loss}
        )

        return total_loss

    def on_validation_epoch_end(self):
        outputs = self._valid_step_outputs
        if not outputs:
            return

        all_preds = {}
        all_labels = {}

        for key in outputs[0]["preds"]:
            all_preds[key] = torch.cat([o["preds"][key] for o in outputs], dim=0)
        for key in outputs[0]["labels"]:
            all_labels[key] = torch.cat([o["labels"][key] for o in outputs], dim=0)

        metrics = self.model.get_metrics(all_preds, all_labels)
        for metric_name, metric_val in metrics.items():
            self.log(f"valid_{metric_name}", metric_val, on_epoch=True, prog_bar=True)

        self._valid_step_outputs.clear()

    # ==================== Test Step ====================

    def test_step(
        self, batch, batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        features, labels = self.unpack_batch(batch)

        preds = self.model(features)
        losses = self.model.get_loss(preds, labels)

        total_loss = losses["total_loss"]

        self.log("test_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)
        for loss_name, loss_val in losses.items():
            if loss_name != "total_loss":
                self.log(f"test_{loss_name}", loss_val, on_step=False, on_epoch=True)

        self._test_step_outputs.append(
            {"preds": preds, "labels": labels, "loss": total_loss}
        )

        return total_loss

    def on_test_epoch_end(self):
        outputs = self._test_step_outputs
        if not outputs:
            return

        all_preds = {}
        all_labels = {}

        for key in outputs[0]["preds"]:
            all_preds[key] = torch.cat([o["preds"][key] for o in outputs], dim=0)
        for key in outputs[0]["labels"]:
            all_labels[key] = torch.cat([o["labels"][key] for o in outputs], dim=0)

        metrics = self.model.get_metrics(all_preds, all_labels)
        for metric_name, metric_val in metrics.items():
            self.log(f"test_{metric_name}", metric_val, on_epoch=True)

        self._test_step_outputs.clear()

    # ==================== Optimizer & Scheduler ====================

    def configure_optimizers(self):
        train_cfg = self.config.get("training", self.config)
        optimizer = _build_optimizer(self.model, train_cfg)
        scheduler = _build_scheduler(optimizer, train_cfg)

        if scheduler is None:
            return optimizer

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
        }
