"""
ESMM — TensorFlow (Keras) 版本。

与 src/models/esmm.py (PyTorch 版) 结构完全一致:
  - 共享 Embedding → CTR Tower → CVR Tower
  - 同一套配置文件 (config/esmm_config.yaml)
  - 同一套 loss 逻辑

框架映射:
    PyTorch                 TensorFlow
    ─────────────           ─────────────────
    nn.Module               keras.Model
    nn.Linear               keras.layers.Dense
    nn.Embedding            keras.layers.Embedding
    nn.BatchNorm1d           keras.layers.BatchNormalization
    F.binary_cross_entropy  keras.losses.binary_crossentropy
    torch.sigmoid           keras.activations.sigmoid
"""

import tensorflow as tf
import keras
import keras.layers as layers

from .base import TfBaseModel
from .registry import TfModelRegistry


def _build_dnn(input_dim: int, units: list, dropout: float = 0.2):
    """构建 DNN 塔 (等效 torch 版 DNN 类)。"""
    model = keras.Sequential()
    for u in units:
        model.add(layers.Dense(u, activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


@TfModelRegistry.register("esmm")
class ESMM(TfBaseModel):
    """ESMM (TensorFlow 版)，与 PyTorch 版共用 config。"""

    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        data_cfg = config.get("data", config)

        embed_dim = model_cfg.get("embed_dim", 16)
        ctr_hidden = model_cfg.get("ctr_hidden_units", [256, 128, 64])
        cvr_hidden = model_cfg.get("cvr_hidden_units", [256, 128, 64])
        dropout = model_cfg.get("dropout", 0.2)

        # Embedding 层 (等效 torch.nn.Embedding)
        self.sparse_embeddings = {}
        for feat_name in data_cfg.get("sparse_features", []):
            vocab_size = data_cfg.get("sparse_vocab_sizes", {}).get(feat_name, 1000)
            self.sparse_embeddings[feat_name] = layers.Embedding(
                vocab_size, embed_dim, mask_zero=True
            )

        dense_dim = len(data_cfg.get("dense_features", []))
        sparse_dim = len(data_cfg.get("sparse_features", [])) * embed_dim
        dnn_input_dim = dense_dim + sparse_dim

        self.ctr_tower = _build_dnn(dnn_input_dim, ctr_hidden, dropout)
        self.cvr_tower = _build_dnn(dnn_input_dim, cvr_hidden, dropout)

    def call(self, inputs, training=False):
        """前向传播 (等效 torch forward)。

        inputs: {"user_id": Tensor, "age": Tensor, ...}
        """
        embeddings = []
        for feat_name, val in inputs.items():
            if feat_name in self.sparse_embeddings:
                emb = self.sparse_embeddings[feat_name](val)
                embeddings.append(tf.reshape(emb, (tf.shape(val)[0], -1)))
            else:
                embeddings.append(
                    tf.reshape(tf.cast(val, tf.float32), (-1, 1))
                )

        x = tf.concat(embeddings, axis=1)

        return {
            "ctr": self.ctr_tower(x, training=training),
            "cvr": self.cvr_tower(x, training=training),
        }

    def get_loss(self, preds, labels) -> dict:
        click = labels["click"]
        conversion = labels["conversion"]
        ctcvr_label = click * conversion

        ctr_loss = keras.losses.binary_crossentropy(click, preds["ctr"])
        ctr_loss = tf.reduce_mean(ctr_loss)

        ctcvr_loss = keras.losses.binary_crossentropy(ctcvr_label, preds["cvr"])
        ctcvr_loss = tf.reduce_mean(ctcvr_loss)

        return {"ctr_loss": ctr_loss, "ctcvr_loss": ctcvr_loss,
                "total_loss": ctr_loss + ctcvr_loss}
