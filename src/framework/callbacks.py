"""
自定义 Lightning Callbacks。
"""

import os
from typing import Optional

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint


def build_callbacks(config: dict) -> list:
    """根据配置构建训练回调列表。

    Args:
        config: 完整配置字典

    Returns:
        回调列表
    """
    callbacks = []
    log_cfg = config.get("logging", config)

    # ---------- Model Checkpoint ----------
    ckpt_dir = log_cfg.get("ckpt_dir", "checkpoints")
    monitor = log_cfg.get("monitor", "valid_ctcvr_loss")
    mode = log_cfg.get("mode", "min")
    save_top_k = log_cfg.get("save_top_k", 3)

    os.makedirs(ckpt_dir, exist_ok=True)

    callbacks.append(
        ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor=monitor,
            mode=mode,
            save_top_k=save_top_k,
            save_last=True,
            filename="{epoch:02d}-{valid_ctcvr_loss:.4f}",
            verbose=True,
        )
    )

    # ---------- Early Stopping ----------
    early_stop_patience = log_cfg.get("early_stop_patience", 5)
    callbacks.append(
        EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=early_stop_patience,
            verbose=True,
        )
    )

    return callbacks
