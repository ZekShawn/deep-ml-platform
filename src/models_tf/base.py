"""
TfBaseModel — TensorFlow 模型基类。

用户在 TF 侧只需继承此类，实现 call() 方法即可。
框架的 TfTrainer 自动处理多卡/混合精度。
"""

import keras


class TfBaseModel(keras.Model):
    """TensorFlow 模型基类。

    子类必须实现:
        call(self, inputs, training=False)      # 前向传播
        get_loss(self, preds, labels)            # 损失计算

    可选:
        get_metrics(self, preds, labels)         # 评估指标
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def get_loss(self, preds, labels) -> dict:
        """返回 {"total_loss": ..., ...} 字典。"""
        raise NotImplementedError("子类必须实现 get_loss")

    def get_metrics(self, preds, labels) -> dict:
        """返回指标字典，可选重写。"""
        return {}
