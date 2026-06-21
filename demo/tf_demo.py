"""
TensorFlow Keras 3 版本演示 — 同一架构模式迁移到 TF。

Keras 3 是框架无关的高级 API，支持多种后端 (TF/JAX/Torch)。
内置 model.fit() 等效于 Lightning Trainer，支持:
  - 单卡/多卡: tf.distribute.MirroredStrategy
  - 多机:      tf.distribute.MultiWorkerMirroredStrategy
  - 混合精度:  keras.mixed_precision
  - 回调:      ModelCheckpoint, EarlyStopping, TensorBoard

用法:
    python demo/tf_demo.py                     # 训练 ESMM (TF 版)
    python demo/tf_demo.py --config cnn        # 训练 CNN (TF 版)
    python demo/tf_demo.py --list_models       # 列出模型
"""

import os, sys, yaml, argparse
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import tensorflow as tf
import keras


# ═══════════════════════════════════════════════════
# 1. 注册器 (框架无关，直接复用)
# ═══════════════════════════════════════════════════

MODEL_REGISTRY = {}

def register(name):
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator

def build_model(name, config):
    cls = MODEL_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"未知模型: {name}, 可选: {list(MODEL_REGISTRY.keys())}")
    return cls(config)


# ═══════════════════════════════════════════════════
# 2. ESMM 模型 (Keras 版)
# ═══════════════════════════════════════════════════
# 映射: torch.nn.Module  → keras.Model
#       torch.nn.Linear  → keras.layers.Dense
#       torch.nn.Embedding → keras.layers.Embedding
#       torch.sigmoid    → keras.activations.sigmoid

@register("esmm")
class ESMM(keras.Model):
    def __init__(self, config):
        super().__init__()
        model_cfg = config.get("model", config)
        data_cfg = config.get("data", config)

        embed_dim = model_cfg.get("embed_dim", 16)

        # Embedding 层 (等效 torch.nn.Embedding)
        self.sparse_embeddings = {}
        for feat_name in data_cfg.get("sparse_features", []):
            vocab_size = data_cfg.get("sparse_vocab_sizes", {}).get(feat_name, 1000)
            self.sparse_embeddings[feat_name] = keras.layers.Embedding(
                vocab_size, embed_dim, mask_zero=True
            )

        dense_dim = len(data_cfg.get("dense_features", []))
        sparse_dim = len(data_cfg.get("sparse_features", [])) * embed_dim
        input_dim = dense_dim + sparse_dim

        # CTR Tower
        self.ctr_tower = self._build_dnn(input_dim, [256, 128, 64])
        # CVR Tower
        self.cvr_tower = self._build_dnn(input_dim, [256, 128, 64])

    def _build_dnn(self, input_dim, units):
        layers = []
        for u in units:
            layers.append(keras.layers.Dense(u, activation="relu"))
            layers.append(keras.layers.BatchNormalization())
            layers.append(keras.layers.Dropout(0.2))
        layers.append(keras.layers.Dense(1, activation="sigmoid"))
        return keras.Sequential(layers)

    def call(self, inputs, training=False):
        """等效 torch forward()。

        inputs: {"user_id": Tensor, "age": Tensor, ...}
        """
        embeddings = []
        for feat, val in inputs.items():
            if feat in self.sparse_embeddings:
                emb = self.sparse_embeddings[feat](val)
                embeddings.append(tf.reshape(emb, (tf.shape(val)[0], -1)))
            else:
                embeddings.append(tf.reshape(tf.cast(val, tf.float32), (-1, 1)))
        x = tf.concat(embeddings, axis=1)
        return {
            "ctr": self.ctr_tower(x, training=training),
            "cvr": self.cvr_tower(x, training=training),
        }


# ═══════════════════════════════════════════════════
# 3. 训练入口 (等效 Lightning Trainer)
# ═══════════════════════════════════════════════════
#
# Keras 内置 trainer 的等效写法:
#
# PyTorch Lightning          TensorFlow Keras 3
# ───────────────────────    ───────────────────────
# pl.Trainer(devices=4)      strategy = MirroredStrategy()
#                            with strategy.scope():
#                                model.compile()
#                                model.fit()
#
# pl.Trainer(precision=16)   keras.mixed_precision.set_global_policy('mixed_float16')
#
# ModelCheckpoint            keras.callbacks.ModelCheckpoint
# EarlyStopping              keras.callbacks.EarlyStopping
# TensorBoardLogger          keras.callbacks.TensorBoard

class TfTrainer:
    """等效 Lightning Trainer 的包装。"""

    def __init__(self, config):
        train_cfg = config.get("training", config)
        self.accelerator = train_cfg.get("accelerator", "auto")
        self.devices = train_cfg.get("devices", "auto")
        self.strategy_name = train_cfg.get("strategy", "auto")
        self.max_epochs = train_cfg.get("max_epochs", 10)
        self.lr = train_cfg.get("learning_rate", 1e-3)

    def _build_strategy(self):
        devices = self.devices
        if devices == "auto" or devices == -1:
            devices = len(tf.config.list_physical_devices('GPU')) or 1

        if devices == "cpu" or not tf.config.list_physical_devices('GPU'):
            return None  # 单 CPU

        if isinstance(devices, str) and devices.isdigit():
            devices = int(devices)

        if self.strategy_name in ("auto", "mirrored"):
            return tf.distribute.MirroredStrategy()
        if self.strategy_name in ("multi_worker_mirrored",):
            return tf.distribute.MultiWorkerMirroredStrategy()
        return None

    def fit(self, model, datamodule):
        strategy = self._build_strategy()

        if strategy:
            print(f"[TF Trainer] 使用策略: {strategy.__class__.__name__}")
            with strategy.scope():
                self._compile_and_fit(model, datamodule)
        else:
            device = "/GPU:0" if tf.config.list_physical_devices('GPU') else "/CPU:0"
            print(f"[TF Trainer] 使用设备: {device}")
            with tf.device(device):
                self._compile_and_fit(model, datamodule)

    def _compile_and_fit(self, model, datamodule):
        datamodule.setup()

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss={"ctr": "binary_crossentropy", "cvr": "binary_crossentropy"},
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                "checkpoints/tf_model.keras", save_best_only=True
            ),
            keras.callbacks.EarlyStopping(patience=5),
            keras.callbacks.TensorBoard(log_dir="logs/tf"),
        ]

        model.fit(
            datamodule.train_dataloader(),
            validation_data=datamodule.val_dataloader(),
            epochs=self.max_epochs,
            callbacks=callbacks,
            verbose=1,
        )


# ═══════════════════════════════════════════════════
# 4. 数据加载
# ═══════════════════════════════════════════════════

class TfDataModule:
    """等效 LightningDataModule。"""
    def __init__(self, config):
        from src.data import RecDataModule
        self._rec_dm = RecDataModule(config)
        self.train_ds = None
        self.val_ds = None

    def setup(self):
        self._rec_dm.setup("fit")
        # 将 PyTorch DataLoader 转为 tf.data.Dataset
        # (生产环境建议直接用 tf.data 从 CSV 读)
        self.train_ds = self._pytorch_to_tf(self._rec_dm.train_dataloader())
        self.val_ds = self._pytorch_to_tf(self._rec_dm.val_dataloader())

    def train_dataloader(self):
        return self.train_ds

    def val_dataloader(self):
        return self.val_ds

    @staticmethod
    def _pytorch_to_tf(pt_loader):
        import torch
        def gen():
            for batch in pt_loader:
                features = batch["features"]
                labels = batch["labels"]
                yield features, {"ctr": labels["click"], "cvr": labels["conversion"]}
        return tf.data.Dataset.from_generator(
            gen,
            output_signature=(
                {k: tf.TensorSpec(shape=(None,), dtype=tf.float32 if k in ['age','income','hour'] else tf.int32)
                 for k in ['age','income','hour','user_id','item_id','cate_id']},
                {"ctr": tf.TensorSpec(shape=(None,), dtype=tf.float32),
                 "cvr": tf.TensorSpec(shape=(None,), dtype=tf.float32)},
            )
        ).prefetch(tf.data.AUTOTUNE)


# ═══════════════════════════════════════════════════
# 5. CLI 入口
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ESMM TF 版")
    parser.add_argument("--config", default="esmm", help="esmm | cnn")
    parser.add_argument("--list_models", action="store_true")
    parser.add_argument("--devices", type=str, default="auto")
    args = parser.parse_args()

    if args.list_models:
        print("已注册模型 (TF 版):")
        for name in MODEL_REGISTRY:
            print(f"  [{name}] -> {MODEL_REGISTRY[name].__name__}")
        return

    config_paths = {
        "esmm": "config/esmm_config.yaml",
        "cnn": "config/cnn_config.yaml",
    }

    with open(config_paths.get(args.config, config_paths["esmm"])) as f:
        config = yaml.safe_load(f)

    model_name = config["model"]["name"]
    print(f"[TF] 构建模型: {model_name}")
    model = build_model(model_name, config)
    model.build(input_shape=(None,))  # 推迟到 fit 时构建

    print(f"[TF] 初始化数据...")
    datamodule = TfDataModule(config)

    trainer = TfTrainer(config)
    trainer.devices = args.devices

    print(f"[TF] 开始训练...")
    trainer.fit(model, datamodule)


if __name__ == "__main__":
    main()
