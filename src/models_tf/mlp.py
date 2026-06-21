"""
MLP — TensorFlow (Keras) 版本。
多层感知机 CTR 基线模型。
"""

import tensorflow as tf
import keras
import keras.layers as layers

from .base import TfBaseModel
from .registry import TfModelRegistry


@TfModelRegistry.register("mlp")
class MLP(TfBaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        data_cfg = config.get("data", config)

        hidden_units = model_cfg.get("mlp_hidden_units", [128, 64])
        dropout = model_cfg.get("mlp_dropout", 0.2)
        embed_dim = model_cfg.get("embed_dim", 16)

        # Embedding
        self.sparse_embeddings = {}
        for feat in data_cfg.get("sparse_features", []):
            vocab = data_cfg.get("sparse_vocab_sizes", {}).get(feat, 1000)
            self.sparse_embeddings[feat] = layers.Embedding(vocab, embed_dim, mask_zero=True)

        dense_dim = len(data_cfg.get("dense_features", []))
        sparse_dim = len(data_cfg.get("sparse_features", [])) * embed_dim
        input_dim = dense_dim + sparse_dim

        # MLP
        model = keras.Sequential()
        for u in hidden_units:
            model.add(layers.Dense(u, activation="relu"))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(dropout))
        model.add(layers.Dense(1, activation="sigmoid"))
        self.mlp = model

    def call(self, inputs, training=False):
        embeddings = []
        for name, val in inputs.items():
            if name in self.sparse_embeddings:
                emb = self.sparse_embeddings[name](val)
                embeddings.append(tf.reshape(emb, (tf.shape(val)[0], -1)))
            else:
                embeddings.append(tf.reshape(tf.cast(val, tf.float32), (-1, 1)))
        x = tf.concat(embeddings, axis=1)
        return {"ctr": self.mlp(x, training=training)}

    def get_loss(self, preds, labels):
        ctr = keras.losses.binary_crossentropy(labels["click"], preds["ctr"])
        ctr = tf.reduce_mean(ctr)
        return {"ctr_loss": ctr, "total_loss": ctr}
