"""
CNN — 简单卷积神经网络，用于 CIFAR-10 图像分类。

演示这套架构可以轻松扩展至计算机视觉领域:
  - 输入: 4D 图像张量 [B, 3, 32, 32]
  - 输出: 10 类分类 logits
  - 损失: CrossEntropy
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel
from .registry import ModelRegistry


@ModelRegistry.register("cnn")
class CNNClassifier(BaseModel):
    """简单 CNN 图像分类器。

    配置参数 (model 字段):
        cnn_channels:    list[int]  — 各卷积层通道数，默认 [32, 64, 128]
        cnn_kernel_size: int        — 卷积核大小，默认 3
        cnn_pool_size:   int        — 池化大小，默认 2
        cnn_fc_units:    list[int]  — 全连接层隐藏单元，默认 [256, 128]
        cnn_dropout:     float      — Dropout，默认 0.5
        image_channels:  int        — 输入图像通道数，默认 3
        num_classes:     int        — 分类数，默认 10
    """

    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)

        channels = model_cfg.get("cnn_channels", [32, 64, 128])
        kernel_size = model_cfg.get("cnn_kernel_size", 3)
        pool_size = model_cfg.get("cnn_pool_size", 2)
        fc_units = model_cfg.get("cnn_fc_units", [256, 128])
        dropout = model_cfg.get("cnn_dropout", 0.5)
        in_channels = model_cfg.get("image_channels", 3)
        num_classes = model_cfg.get("num_classes", 10)

        print(
            f"[CNN] channels={channels}, fc={fc_units}, "
            f"num_classes={num_classes}, dropout={dropout}"
        )

        # ---------- 卷积层 ----------
        conv_layers = []
        c_in = in_channels
        for c_out in channels:
            conv_layers.extend([
                nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(pool_size),
            ])
            c_in = c_out

        self.conv = nn.Sequential(*conv_layers)

        # ---------- 计算展平后的维度 ----------
        # CIFAR-10: 32x32, 经过 3 次 pool(2) → 4x4
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 32, 32)
            conv_out = self.conv(dummy)
            flattened_dim = conv_out.view(1, -1).size(1)
        print(f"  conv_out shape: {conv_out.shape[1:]}, flattened_dim={flattened_dim}")

        # ---------- 全连接层 ----------
        fc_layers = []
        in_dim = flattened_dim
        for units in fc_units:
            fc_layers.extend([
                nn.Linear(in_dim, units),
                nn.BatchNorm1d(units),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = units

        fc_layers.append(nn.Linear(in_dim, num_classes))
        self.fc = nn.Sequential(*fc_layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x: 图像张量 [B, C, H, W]

        Returns:
            {"logits": [B, num_classes], "probs": [B, num_classes]}
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        probs = F.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs}

    def get_loss(
        self,
        preds: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """交叉熵损失。

        Args:
            preds: {"logits": [B, C], "probs": [B, C]}
            labels: [B] 类别索引

        Returns:
            {"ce_loss": ..., "total_loss": ...}
        """
        ce_loss = F.cross_entropy(preds["logits"], labels.long())
        return {"ce_loss": ce_loss, "total_loss": ce_loss}
