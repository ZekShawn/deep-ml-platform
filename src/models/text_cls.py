"""
TextClassifier — 基于 EmbeddingBag 的文本分类模型。

使用 PyTorch 内置的 nn.EmbeddingBag（不需要 transformers），
演示这套架构可以扩展至自然语言处理领域:
  - 输入: {"input_ids": [B, seq_len], "offsets": [B]}
  - 输出: 分类 logits
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel
from .registry import ModelRegistry


@ModelRegistry.register("text_cls")
class TextClassifier(BaseModel):
    """基于 EmbeddingBag 的文本分类器。

    配置参数 (model 字段):
        vocab_size:     int    — 词汇表大小，默认 50000
        embed_dim:      int    — Embedding 维度，默认 128
        num_classes:    int    — 分类数，默认 2
        text_dropout:   float  — Dropout，默认 0.5
        text_padding_idx: int  — padding 索引，默认 0
    """

    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)

        vocab_size = model_cfg.get("vocab_size", 50000)
        embed_dim = model_cfg.get("embed_dim", 128)
        num_classes = model_cfg.get("num_classes", 2)
        dropout = model_cfg.get("text_dropout", 0.5)
        padding_idx = model_cfg.get("text_padding_idx", 0)

        print(
            f"[TextClassifier] vocab={vocab_size}, embed={embed_dim}, "
            f"num_classes={num_classes}, dropout={dropout}"
        )

        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            mode="mean",
            padding_idx=padding_idx,
        )

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.BatchNorm1d(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x: {"input_ids": [B, seq_len], "offsets": [B]}

        Returns:
            {"logits": [B, num_classes], "probs": [B, num_classes]}
        """
        input_ids = x["input_ids"]
        offsets = x.get("offsets", None)

        if offsets is not None:
            embedded = self.embedding(input_ids, offsets)
        else:
            # 无 offsets 时，假设 input_ids 是一维已拼接的序列
            embedded = self.embedding(input_ids)

        logits = self.classifier(embedded)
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
