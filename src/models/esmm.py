"""
ESMM (Entire Space Multi-Task Model) — 全空间多任务模型。

论文: "Entire Space Multi-Task Model: An Effective Approach for Estimating
        Post-Click Conversion Rate" (SIGIR 2018)

核心思想:
    - 联合建模 CTR、CVR 和 CTCVR
    - 共享 Embedding 层
    - pCTCVR = pCVR * pCTR
    - 利用 CTCVR 和 CTR 的监督信号在全空间上训练 CVR
      从而解决样本选择偏差 (SSB) 和数据稀疏 (DS) 问题

网络结构:
    Input → Shared Embedding → [CTR Tower, CVR Tower] → Outputs
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel
from .registry import ModelRegistry


class DNN(nn.Module):
    """多层全连接网络 (MLP)。"""

    def __init__(
        self,
        input_dim: int,
        hidden_units: list,
        activation: str = "relu",
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.use_batch_norm = use_batch_norm

        act_fn = {"relu": nn.ReLU, "prelu": nn.PReLU, "leaky_relu": nn.LeakyReLU}.get(
            activation, nn.ReLU
        )

        in_dim = input_dim
        for units in hidden_units:
            self.layers.append(nn.Linear(in_dim, units))
            if use_batch_norm:
                self.bn_layers.append(nn.BatchNorm1d(units))
            else:
                self.bn_layers.append(nn.Identity())
            in_dim = units

        # 最后一层输出到 1
        self.output_layer = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, bn in zip(self.layers, self.bn_layers):
            x = layer(x)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
        x = self.output_layer(x)
        return x


@ModelRegistry.register("esmm")
class ESMM(BaseModel):
    """ESMM (Entire Space Multi-Task Model)。

    Args:
        config: 配置字典，需包含:
            - embed_dim: Embedding 维度
            - ctr_hidden_units: CTR Tower 隐藏层
            - cvr_hidden_units: CVR Tower 隐藏层
            - activation: 激活函数
            - dropout: Dropout 比率
            - use_batch_norm: 是否使用 BatchNorm
            - dense_features: 连续特征列表
            - sparse_features: 稀疏特征列表
            - sparse_vocab_sizes: 各稀疏特征的词汇表大小
    """

    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        data_cfg = config.get("data", config)

        self.dense_feat_names = data_cfg.get("dense_features", [])
        self.sparse_feat_names = data_cfg.get("sparse_features", [])
        sparse_vocab_sizes = data_cfg.get("sparse_vocab_sizes", {})

        embed_dim = model_cfg.get("embed_dim", 16)
        ctr_hidden = model_cfg.get("ctr_hidden_units", [256, 128, 64])
        cvr_hidden = model_cfg.get("cvr_hidden_units", [256, 128, 64])
        activation = model_cfg.get("activation", "relu")
        dropout = model_cfg.get("dropout", 0.0)
        use_bn = model_cfg.get("use_batch_norm", False)

        # ---------- Shared Embedding Layer ----------
        self.sparse_embeddings = nn.ModuleDict()
        for feat_name in self.sparse_feat_names:
            vocab_size = sparse_vocab_sizes.get(feat_name, 1000)
            self.sparse_embeddings[feat_name] = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embed_dim,
                padding_idx=0,
            )

        # ---------- 计算 DNN 输入维度 ----------
        self.dense_input_dim = len(self.dense_feat_names)
        self.sparse_input_dim = len(self.sparse_feat_names) * embed_dim
        dnn_input_dim = self.dense_input_dim + self.sparse_input_dim

        # ---------- CTR Tower ----------
        self.ctr_tower = DNN(
            input_dim=dnn_input_dim,
            hidden_units=ctr_hidden,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_bn,
        )

        # ---------- CVR Tower ----------
        self.cvr_tower = DNN(
            input_dim=dnn_input_dim,
            hidden_units=cvr_hidden,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_bn,
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.01)

    def _get_embedding(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """提取并拼接所有特征的 Embedding。

        Args:
            x: 输入特征字典

        Returns:
            拼接后的特征向量 [B, dense_dim + sparse_dim * embed_dim]
        """
        embeddings = []

        # Dense 特征: 直接拼接
        if self.dense_feat_names:
            dense_tensors = [
                x[feat].float().view(-1, 1) for feat in self.dense_feat_names
            ]
            embeddings.append(torch.cat(dense_tensors, dim=1))

        # Sparse 特征: Embedding 查找 + 展平拼接
        for feat_name in self.sparse_feat_names:
            embed = self.sparse_embeddings[feat_name](x[feat_name].long())
            embeddings.append(embed)

        return torch.cat(embeddings, dim=1)

    def forward(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x: 输入特征字典，包含:
                - dense 特征名 → [B, 1] 的 Tensor
                - sparse 特征名 → [B, 1] 的 Tensor

        Returns:
            {"ctr": pCTR, "cvr": pCVR, "ctcvr": pCTCVR}
            所有输出形状 [B, 1]
        """
        embedding = self._get_embedding(x)

        ctr_logit = self.ctr_tower(embedding)
        cvr_logit = self.cvr_tower(embedding)

        ctr = torch.sigmoid(ctr_logit)
        cvr = torch.sigmoid(cvr_logit)
        ctcvr = ctr * cvr

        return {"ctr": ctr, "cvr": cvr, "ctcvr": ctcvr}

    def get_loss(
        self,
        preds: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """计算损失。

        ESMM 论文损失:
            L = L_ctr(θ_ctr) + L_ctcvr(θ_ctr, θ_cvr)

        L_ctr: 点击率的 BCE Loss
        L_ctcvr: 点击且转化的 BCE Loss（隐式包含 CVR 学习）

        注意: 在原始 ESMM 中，CVR 没有直接的监督信号，
        CVR 通过学习 CTCVR = CVR * CTR 来优化。

        Args:
            preds: {"ctr": ..., "cvr": ..., "ctcvr": ...}
            labels: {"click": ..., "conversion": ...}

        Returns:
            {"ctr_loss": ..., "ctcvr_loss": ..., "total_loss": ...}
        """
        click = labels.get("click").float().view(-1, 1)
        conversion = labels.get("conversion").float().view(-1, 1)

        # CTCVR 标签: 点击且转化 = click & conversion
        ctcvr_label = click * conversion

        # CTR Loss (点击率)
        ctr_loss = F.binary_cross_entropy(preds["ctr"], click, reduction="mean")

        # CTCVR Loss (点击且转化率)
        ctcvr_loss = F.binary_cross_entropy(
            preds["ctcvr"], ctcvr_label, reduction="mean"
        )

        total_loss = ctr_loss + ctcvr_loss

        return {
            "ctr_loss": ctr_loss,
            "ctcvr_loss": ctcvr_loss,
            "total_loss": total_loss,
        }
