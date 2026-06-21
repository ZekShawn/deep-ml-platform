"""
MLP (Multi-Layer Perceptron) — 多层感知机，用作 CTR 预估基线模型。

这是一个简单的二分类 MLP，不包含 Embedding 层，仅用于演示:
  - 如何注册一个新模型
  - 如何从配置中读取自定义参数
  - 模型与框架如何解耦
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel
from .registry import ModelRegistry


@ModelRegistry.register("mlp")
class MLP(BaseModel):
    """多层感知机 CTR 模型。

    配置参数 (model 字段):
        mlp_hidden_units: list[int]   — 隐藏层维度，默认 [128, 64]
        mlp_activation:   str         — 激活函数，默认 "relu"
        mlp_dropout:      float       — Dropout 比率，默认 0.2
        input_dim:        int         — 输入特征维度（若提供则自动跳过特征拼接计算）

    数据参数 (data 字段):
        dense_features:   list[str]   — 连续特征列名
        sparse_features:  list[str]   — 稀疏特征列名
        sparse_vocab_sizes: dict      — 各稀疏特征的词汇表大小
        embed_dim:        int         — 稀疏特征 Embedding 维度
    """

    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        data_cfg = config.get("data", config)

        # ---------- 解析自定义参数（带默认值） ----------
        hidden_units = model_cfg.get("mlp_hidden_units", [128, 64])
        activation = model_cfg.get("mlp_activation", "relu")
        dropout = model_cfg.get("mlp_dropout", 0.2)

        # ---------- 解析数据相关参数 ----------
        dense_features = data_cfg.get("dense_features", [])
        sparse_features = data_cfg.get("sparse_features", [])
        sparse_vocab_sizes = data_cfg.get("sparse_vocab_sizes", {})
        embed_dim = model_cfg.get("embed_dim", 16) or data_cfg.get("embed_dim", 16)

        self.dense_feat_names = dense_features
        self.sparse_feat_names = sparse_features

        # ---------- 可选：直接指定 input_dim 则跳过特征拼接 ----------
        input_dim = model_cfg.get("input_dim", None)
        if input_dim is None:
            # 自动计算输入维度
            dense_dim = len(dense_features)
            sparse_dim = len(sparse_features) * embed_dim
            input_dim = dense_dim + sparse_dim

        print(f"[MLP] input_dim={input_dim}, hidden={hidden_units}, dropout={dropout}")

        # ---------- 稀疏特征 Embedding ----------
        self.sparse_embeddings = nn.ModuleDict()
        for feat_name in sparse_features:
            vocab_size = sparse_vocab_sizes.get(feat_name, 1000)
            self.sparse_embeddings[feat_name] = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embed_dim,
                padding_idx=0,
            )

        # ---------- 构建 MLP 网络 ----------
        layers = []
        in_dim = input_dim
        act_fn = {"relu": nn.ReLU, "prelu": nn.PReLU, "leaky_relu": nn.LeakyReLU}.get(
            activation, nn.ReLU
        )

        for units in hidden_units:
            layers.append(nn.Linear(in_dim, units))
            layers.append(nn.BatchNorm1d(units))
            layers.append(act_fn())
            layers.append(nn.Dropout(dropout))
            in_dim = units

        layers.append(nn.Linear(in_dim, 1))

        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.01)

    def _get_embedding(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """拼接 dense 和 sparse 特征为一个向量。"""
        embeddings = []

        if self.dense_feat_names:
            dense_tensors = [
                x[feat].float().view(-1, 1) for feat in self.dense_feat_names
            ]
            embeddings.append(torch.cat(dense_tensors, dim=1))

        for feat_name in self.sparse_feat_names:
            embed = self.sparse_embeddings[feat_name](x[feat_name].long())
            embeddings.append(embed)

        return torch.cat(embeddings, dim=1)

    def forward(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x: 特征字典

        Returns:
            {"ctr": pCTR, shape=[B, 1]}
        """
        embedding = self._get_embedding(x)
        logit = self.mlp(embedding)
        ctr = torch.sigmoid(logit)
        return {"ctr": ctr}

    def get_loss(
        self,
        preds: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """二分类交叉熵损失。

        Args:
            preds: {"ctr": ...}
            labels: {"click": ..., ...}

        Returns:
            {"ctr_loss": ..., "total_loss": ...}
        """
        click = labels.get("click").float().view(-1, 1)
        ctr_loss = F.binary_cross_entropy(preds["ctr"], click, reduction="mean")

        return {"ctr_loss": ctr_loss, "total_loss": ctr_loss}
