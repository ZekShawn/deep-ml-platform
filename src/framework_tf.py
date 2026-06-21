"""
framework_tf — TensorFlow 训练框架 (单文件)。

等效于 src/framework/ 在 PyTorch 侧的功能，但使用 TF/Keras:
  - TfTrainer: 包装 model.fit() + 分布策略
  - TfDataModule: tf.data 数据加载
  - 回调: Checkpoint + EarlyStopping + TensorBoard

用户无需了解以下细节，只需写模型 + 配置。
"""

import os
import sys
from typing import Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import keras
import numpy as np
import yaml


# ═══════════════════════════════════════════════════
# TfDataModule — TF 数据加载
# ═══════════════════════════════════════════════════

class TfRecDataModule:
    """推荐系统 TF 数据加载。

    和 PyTorch 侧的 RecDataModule 接收同一份 config。
    从 CSV 读取数据并生成 tf.data.Dataset。
    """

    def __init__(self, config: dict):
        data_cfg = config.get("data", config)
        self.train_path = data_cfg.get("train_path", "data/train.csv")
        self.valid_path = data_cfg.get("valid_path", "data/valid.csv")
        self.batch_size = int(data_cfg.get("batch_size", 4096))
        self.dense_features = data_cfg.get("dense_features", [])
        self.sparse_features = data_cfg.get("sparse_features", [])
        self.click_col = data_cfg.get("click_col", "click")
        self.conversion_col = data_cfg.get("conversion_col", "conversion")
        self.all_feature_cols = self.dense_features + self.sparse_features

    def _csv_to_dataset(self, path: str, shuffle: bool = False) -> tf.data.Dataset:
        """CSV → tf.data.Dataset，自动推断列类型。"""
        # 列类型映射
        col_types = {}
        for c in self.dense_features:
            col_types[c] = tf.float32
        for c in self.sparse_features:
            col_types[c] = tf.int64
        col_types[self.click_col] = tf.float32
        col_types[self.conversion_col] = tf.float32

        dataset = tf.data.experimental.make_csv_dataset(
            file_pattern=path,
            batch_size=self.batch_size,
            column_defaults={c: col_types[c] for c in col_types},
            label_name=None,  # 我们手动分特征/标签
            num_epochs=1,
            shuffle=shuffle,
            shuffle_buffer_size=10000 if shuffle else 1,
            prefetch_buffer_size=tf.data.AUTOTUNE,
        )

        def split_features_labels(row):
            features = {c: row[c] for c in self.all_feature_cols}
            labels = {
                "click": tf.reshape(row[self.click_col], (-1, 1)),
                "conversion": tf.reshape(row[self.conversion_col], (-1, 1)),
            }
            return features, labels

        return dataset.map(split_features_labels).prefetch(tf.data.AUTOTUNE)

    def train_dataloader(self) -> tf.data.Dataset:
        return self._csv_to_dataset(self.train_path, shuffle=True)

    def val_dataloader(self) -> tf.data.Dataset:
        return self._csv_to_dataset(self.valid_path, shuffle=False)


class TfCvDataModule:
    """CV 数据加载 (CIFAR-10/100)，等效 PyTorch 的 CvDataModule。"""

    def __init__(self, config: dict):
        data_cfg = config.get("data", config)
        self.dataset_name = data_cfg.get("dataset", "cifar10").lower()
        self.data_dir = data_cfg.get("data_dir", "data/")
        self.batch_size = int(data_cfg.get("batch_size", 256))

    def _normalize(self, image, label):
        mean = tf.constant([0.4914, 0.4822, 0.4465])
        std = tf.constant([0.2023, 0.1994, 0.2010])
        image = tf.cast(image, tf.float32) / 255.0
        image = (image - mean) / std
        return image, label

    def train_dataloader(self) -> tf.data.Dataset:
        (x_train, y_train), _ = getattr(tf.keras.datasets, self.dataset_name).load_data()
        ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
        ds = ds.map(self._normalize, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.shuffle(50000).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    def val_dataloader(self) -> tf.data.Dataset:
        (_, _), (x_test, y_test) = getattr(tf.keras.datasets, self.dataset_name).load_data()
        ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
        ds = ds.map(self._normalize, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        return ds


class TfNlpDataModule:
    """NLP 数据加载 (合成数据)，等效 PyTorch 的 NlpDataModule。"""

    def __init__(self, config: dict):
        data_cfg = config.get("data", config)
        model_cfg = config.get("model", config)
        self.num_train = int(data_cfg.get("train_samples", 10000))
        self.num_valid = int(data_cfg.get("valid_samples", 2000))
        self.batch_size = int(data_cfg.get("batch_size", 128))
        self.vocab_size = int(data_cfg.get("vocab_size") or model_cfg.get("vocab_size", 50000))
        self.max_seq_len = int(data_cfg.get("max_seq_len", 64))
        self.num_classes = int(data_cfg.get("num_classes") or model_cfg.get("num_classes", 2))

    def _synthetic_ds(self, num_samples: int) -> tf.data.Dataset:
        import numpy as np
        x = np.random.randint(1, self.vocab_size, (num_samples, self.max_seq_len))
        y = np.random.randint(0, self.num_classes, (num_samples,))
        ds = tf.data.Dataset.from_tensor_slices(({"input_ids": x}, y))
        return ds

    def train_dataloader(self) -> tf.data.Dataset:
        return self._synthetic_ds(self.num_train).shuffle(10000).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

    def val_dataloader(self) -> tf.data.Dataset:
        return self._synthetic_ds(self.num_valid).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)


# ═══════════════════════════════════════════════════
# TfTrainer — 等效 Lightning Trainer
# ═══════════════════════════════════════════════════
#
# Lightning                    TF 等效
# ─────────────────────────    ──────────────────────
# pl.Trainer(devices=4)        MirroredStrategy()
# pl.Trainer(strategy="ddp")   MultiWorkerMirroredStrategy()
# pl.Trainer(precision=16)     mixed_float16 policy
# ModelCheckpoint              keras.callbacks.ModelCheckpoint
# EarlyStopping                keras.callbacks.EarlyStopping
# TensorBoardLogger            keras.callbacks.TensorBoard

class TfTrainer:
    """等效 Lightning Trainer 的 TF 包装。

    自动处理:
      - CPU / 单 GPU / 多 GPU / 多机
      - 混合精度
      - Checkpoint / EarlyStopping / TensorBoard
    """

    def __init__(self, config: dict):
        train_cfg = config.get("training", config)
        log_cfg = config.get("logging", config)

        self.max_epochs = int(train_cfg.get("max_epochs", 10))
        self.lr = float(train_cfg.get("learning_rate", 1e-3))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.0))

        # 设备与策略
        accelerator = train_cfg.get("accelerator", "auto")
        devices = train_cfg.get("devices", "auto")
        strategy_name = train_cfg.get("strategy", "auto")
        precision = train_cfg.get("precision", "32-true")

        # 混合精度
        if precision in ("16-mixed", "mixed_float16"):
            keras.mixed_precision.set_global_policy("mixed_float16")
            print("[TF] 混合精度: mixed_float16")

        # 分布策略
        self.strategy = self._build_strategy(accelerator, devices, strategy_name)

        # 日志与回调
        self.log_dir = log_cfg.get("log_dir", "logs")
        self.ckpt_dir = log_cfg.get("ckpt_dir", "checkpoints")
        self.monitor = log_cfg.get("monitor", "val_loss")
        self.mode = log_cfg.get("mode", "min")
        self.patience = int(log_cfg.get("early_stop_patience", 5))
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def _build_strategy(self, accelerator, devices, strategy_name):
        """根据配置构建 TF 分布策略。"""
        if accelerator == "cpu":
            return None

        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            print("[TF] 无 GPU，使用 CPU")
            return None

        # 解析 devices
        if devices in ("auto", -1, "-1"):
            num_devices = len(gpus)
        elif isinstance(devices, str) and devices.isdigit():
            num_devices = int(devices)
            gpus_to_use = gpus[:num_devices]
            tf.config.set_visible_devices(gpus_to_use, "GPU")
        else:
            num_devices = len(gpus)

        # 选择策略
        s = str(strategy_name).lower()
        if s in ("auto", "mirrored"):
            strategy = tf.distribute.MirroredStrategy()
        elif s == "multi_worker_mirrored":
            strategy = tf.distribute.MultiWorkerMirroredStrategy()
        else:
            strategy = None

        if strategy:
            print(f"[TF] 分布策略: {strategy.__class__.__name__} ({num_devices} GPU)")
        else:
            print(f"[TF] 单设备训练 ({num_devices} GPU)")

        return strategy

    def _build_callbacks(self):
        return [
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(self.ckpt_dir, "tf_model.keras"),
                monitor=self.monitor,
                mode=self.mode,
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor=self.monitor,
                mode=self.mode,
                patience=self.patience,
                verbose=1,
            ),
            keras.callbacks.TensorBoard(
                log_dir=os.path.join(self.log_dir, "tf"),
                histogram_freq=1,
            ),
        ]

    def compile_and_fit(self, model: keras.Model, train_ds, val_ds):
        """编译并训练模型。"""
        model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=self.lr, weight_decay=self.weight_decay
            ),
            loss=keras.losses.BinaryCrossentropy(),
            metrics=["accuracy"],
        )

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.max_epochs,
            callbacks=self._build_callbacks(),
            verbose=2,
        )
        return history

    def fit(self, model: keras.Model, datamodule):
        """入口：自动处理分布策略 + 数据 + 训练。"""
        train_ds = datamodule.train_dataloader()
        val_ds = datamodule.val_dataloader()

        if self.strategy:
            with self.strategy.scope():
                return self.compile_and_fit(model, train_ds, val_ds)
        else:
            return self.compile_and_fit(model, train_ds, val_ds)

    def list_devices(self):
        """打印设备信息。"""
        gpus = tf.config.list_physical_devices("GPU")
        print(f"[TF] 可用设备: {len(gpus)} GPU")
        for i, gpu in enumerate(gpus):
            print(f"  [{i}] {gpu}")


# ═══════════════════════════════════════════════════
# 便利函数: 从配置构建 TF 训练全流程
# ═══════════════════════════════════════════════════

def run_tf(config: dict):
    """从配置运行 TF 训练 (等效 torch 侧的 main())。"""
    from src.models_tf import TfModelRegistry

    model_name = config.get("model", {}).get("name", "esmm")
    print(f"[TF] 构建模型: {model_name}")
    print(f"[TF] 已注册 TF 模型: {TfModelRegistry.list_models()}")

    model = TfModelRegistry.build_model(model_name, config)
    total_params = sum(
        np.prod(w.shape) for w in model.trainable_weights
    )
    print(f"[TF] 参数量: {total_params:,}")

    # 根据 data.module 选择对应的 TF DataModule
    dm_name = config.get("data", {}).get("module", "rec")
    dm_map = {
        "rec": TfRecDataModule,
        "cv":  TfCvDataModule,
        "nlp": TfNlpDataModule,
    }
    dm_cls = dm_map.get(dm_name)
    if dm_cls is None:
        raise KeyError(f"TF 暂不支持 DataModule: '{dm_name}'，可选: {list(dm_map.keys())}")
    print(f"[TF] 数据模块: {dm_name} → {dm_cls.__name__}")
    datamodule = dm_cls(config)

    trainer = TfTrainer(config)
    trainer.list_devices()

    print(f"[TF] 开始训练...")
    trainer.fit(model, datamodule)
    print(f"[TF] 训练完成!")

    return model
