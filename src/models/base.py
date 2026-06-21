"""
BaseModel — 所有推荐模型的抽象基类。

所有模型必须继承 BaseModel 并实现:
    - forward(): 前向传播
    - get_loss(): 损失计算
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """模型基类，所有模型必须继承此类。

    这个接口是领域无关的，适用于:
        - 推荐系统: forward(x: dict, labels: dict)
        - 计算机视觉: forward(x: Tensor[B,C,H,W], labels: Tensor[B])
        - 自然语言处理: forward(x: dict, labels: Tensor[B])
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self._name = self.__class__.__name__

    @abstractmethod
    def forward(self, x: Any) -> Dict[str, torch.Tensor]:
        """前向传播，返回预测结果字典。

        Args:
            x: 模型输入，具体类型由子类决定
               - 推荐: Dict[str, Tensor] (特征字典)
               - CV:   Tensor[B, C, H, W] (图像)
               - NLP:  Dict[str, Tensor] (input_ids, attention_mask)

        Returns:
            预测结果字典，如 {"ctr": ..., "logits": ..., "mask_logits": ...}
        """
        raise NotImplementedError("子类必须实现 forward 方法")

    @abstractmethod
    def get_loss(
        self,
        preds: Dict[str, torch.Tensor],
        labels: Any,
    ) -> Dict[str, torch.Tensor]:
        """计算损失。

        Args:
            preds: forward 返回的预测结果
            labels: 标签，具体类型由子类决定
                   - 推荐: Dict[str, Tensor]
                   - CV:   Tensor[B] (类别索引)
                   - NLP:  Dict[str, Tensor] 或 Tensor[B]

        Returns:
            损失字典，必须包含 "total_loss"，其余子损失可选
        """
        raise NotImplementedError("子类必须实现 get_loss 方法")

    def get_metrics(
        self,
        preds: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """计算评估指标（可选重写）。

        Args:
            preds: 预测结果
            labels: 标签

        Returns:
            指标字典
        """
        metrics = {}
        for key in preds:
            if key in labels:
                pred = preds[key].detach()
                label = labels[key].detach()
                # AUC 近似：使用正样本平均分 - 负样本平均分作为简单代理指标
                pos_mask = label == 1
                if pos_mask.any() and (~pos_mask).any():
                    pos_avg = pred[pos_mask].mean()
                    neg_avg = pred[~pos_mask].mean()
                    metrics[f"{key}_gap"] = pos_avg - neg_avg
        return metrics

    @property
    def name(self) -> str:
        return self._name

    def extra_repr(self) -> str:
        return f"name={self._name}"
