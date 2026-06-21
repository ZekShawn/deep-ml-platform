"""
CNN — TensorFlow (Keras) 版本。
CIFAR-10 图像分类。
"""

import keras
import keras.layers as layers
import tensorflow as tf

from .base import TfBaseModel
from .registry import TfModelRegistry

# 用于计算展平维度的辅助
def _conv_output_shape(input_shape, conv_model):
    return conv_model(tf.zeros((1, *input_shape))).shape[1:]


@TfModelRegistry.register("cnn")
class CNNClassifier(TfBaseModel):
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

        # 卷积层
        conv = keras.Sequential()
        c_in = in_channels
        for c_out in channels:
            conv.add(layers.Conv2D(c_out, kernel_size, padding="same", activation="relu"))
            conv.add(layers.BatchNormalization())
            conv.add(layers.MaxPooling2D(pool_size))
            c_in = c_out
        self.conv = conv

        # 计算展平维度
        dummy_shape = (32, 32, in_channels) if keras.backend.image_data_format() == "channels_last" else (in_channels, 32, 32)
        flat_dim = int(tf.reduce_prod(_conv_output_shape(dummy_shape, conv)))

        # 全连接层
        fc = keras.Sequential()
        fc.add(layers.Flatten())
        for u in fc_units:
            fc.add(layers.Dense(u, activation="relu"))
            fc.add(layers.BatchNormalization())
            fc.add(layers.Dropout(dropout))
        fc.add(layers.Dense(num_classes, activation="softmax"))
        self.fc = fc

    def call(self, inputs, training=False):
        x = self.conv(inputs, training=training)
        x = self.fc(x, training=training)
        return {"logits": x, "probs": x}

    def get_loss(self, preds, labels):
        ce = keras.losses.sparse_categorical_crossentropy(labels, preds["logits"])
        ce = tf.reduce_mean(ce)
        return {"ce_loss": ce, "total_loss": ce}
