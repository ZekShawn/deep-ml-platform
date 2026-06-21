"""
TextClassifier — TensorFlow (Keras) 版本。
基于 Embedding + GlobalAveragePooling1D 的文本分类。
等效 PyTorch 版的 EmbeddingBag。
"""

import tensorflow as tf
import keras
import keras.layers as layers

from .base import TfBaseModel
from .registry import TfModelRegistry


@TfModelRegistry.register("text_cls")
class TextClassifier(TfBaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)

        vocab_size = model_cfg.get("vocab_size", 50000)
        embed_dim = model_cfg.get("embed_dim", 128)
        num_classes = model_cfg.get("num_classes", 2)
        dropout = model_cfg.get("text_dropout", 0.5)

        self.embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pool = layers.GlobalAveragePooling1D()
        self.classifier = keras.Sequential([
            layers.Dense(embed_dim // 2, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ])

    def call(self, inputs, training=False):
        # inputs: {"input_ids": [B, seq_len], ...}
        x = inputs["input_ids"]
        x = self.embedding(x)
        x = self.pool(x)
        x = self.classifier(x, training=training)
        return {"logits": x, "probs": x}

    def get_loss(self, preds, labels):
        ce = keras.losses.sparse_categorical_crossentropy(labels, preds["logits"])
        ce = tf.reduce_mean(ce)
        return {"ce_loss": ce, "total_loss": ce}
