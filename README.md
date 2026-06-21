# Multi-Framework Training Platform

基于 PyTorch + TensorFlow 的多领域训练平台。**一套配置文件，两套训练引擎。**

```
Security/
├── config/                        # 配置文件（框架无关：torch/tf 共用）
│   ├── esmm_config.yaml           # 推荐: ESMM 多任务 CVR 预估
│   ├── mlp_config.yaml            # 推荐: MLP  单任务 CTR 预估
│   ├── cnn_config.yaml            # CV:   CNN  图像分类 (CIFAR-10)
│   └── text_cls_config.yaml       # NLP:  Text  文本分类 (合成数据)
│
├── src/models/                    # PyTorch 模型
│   ├── base.py                    #   BaseModel (nn.Module)
│   ├── registry.py                #   @register("name")
│   ├── esmm.py, mlp.py, cnn.py, text_cls.py
│   └── __init__.py
│
├── src/models_tf/                 # TensorFlow 模型（与 models/ 并列）
│   ├── base.py                    #   TfBaseModel (keras.Model)
│   ├── registry.py                #   @TfModelRegistry.register("name")
│   ├── esmm.py, mlp.py, cnn.py, text_cls.py
│   └── __init__.py
│
├── src/framework/                 # PyTorch 训练框架
│   ├── lightning_module.py        #   ModelLightningModule + unpack_batch
│   └── callbacks.py               #   Checkpoint + EarlyStopping
│
├── src/framework_tf.py            # TensorFlow 训练框架（单文件）
│                                   #   TfTrainer + MirroredStrategy
│                                   #   TfRecDataModule / TfCvDataModule / TfNlpDataModule
│
├── src/data/                      # PyTorch DataModules
│   ├── dataset.py                 #   RecDataModule (CSV)
│   ├── cv_data.py                 #   CvDataModule (CIFAR-10)
│   └── nlp_data.py                #   NlpDataModule (文本)
│
├── src/train.py                   # 统一入口: --framework torch|tf
├── requirements.txt
└── README.md
```

---

## 双框架架构

```
                              config/*.yaml
                                   │
                    ┌──────────────┴──────────────┐
                    │                             │
              framework: "torch"             framework: "tf"
                    │                             │
              ┌─────┴──────┐               ┌─────┴──────┐
              │            │               │            │
         ModelRegistry    │          TfModelRegistry   │
         (torch models)   │          (tf models)       │
              │            │               │            │
         BaseModel        │          TfBaseModel       │
         nn.Module        │          keras.Model       │
              │            │               │            │
     ModelLightningModule │          TfTrainer         │
         training_step()  │          model.fit()       │
         unpack_batch()   │          MirroredStrategy  │
         configure_opt()  │          Callbacks         │
              │            │               │            │
         pl.Trainer       │          Keras fit()       │
    (单卡/多卡/多机/混合精度)        (单卡/多卡/多机/混合精度)
              │                             │
         ─────┴──────────────┬──────────────┴────
                             │
                      RecDataModule / CvDataModule / NlpDataModule
                      (统一数据接口，框架内部适配)
```

### 核心原则

| 层面 | 框架共享 | 框架独立 |
|------|---------|----------|
| **配置文件** | ✅ 同一份 `config/*.yaml` | — |
| **模型代码** | — | `src/models/` (torch) vs `src/models_tf/` (tf) |
| **训练入口** | `src/train.py` (根据 `--framework` 分发) | 内部调用不同引擎 |
| **设备管理** | CLI 参数统一 (`--devices 4`) | 分别映射到 Lightning / MirroredStrategy |
| **数据加载** | 同一批 CSV/CIFAR/文本数据 | Torch 用 DataLoader，TF 用 tf.data |

---

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 列出所有模型

```bash
python src/train.py --list_models
```

输出:
```
已注册的 PyTorch 模型:
  [esmm]     → ESMM
  [mlp]      → MLP
  [cnn]      → CNNClassifier
  [text_cls] → TextClassifier

已注册的 TensorFlow 模型:
  [esmm]     → ESMM
  [mlp]      → MLP
  [cnn]      → CNNClassifier
  [text_cls] → TextClassifier
```

### 运行命令对照

| 任务 | PyTorch (默认) | TensorFlow |
|------|---------------|------------|
| ESMM (推荐) | `python src/train.py --config config/esmm_config.yaml` | 加 `--framework tf` |
| MLP (推荐) | `python src/train.py --config config/mlp_config.yaml` | 加 `--framework tf` |
| CNN (CV) | `python src/train.py --config config/cnn_config.yaml` | 加 `--framework tf` |
| TextCls (NLP) | `python src/train.py --config config/text_cls_config.yaml` | 加 `--framework tf` |

```bash
# 示例：用 TensorFlow 训练 ESMM
python src/train.py --config config/esmm_config.yaml --framework tf

# 示例：TF 多卡训练
python src/train.py --config config/esmm_config.yaml --framework tf --devices 4

# 示例：TF 混合精度
python src/train.py --config config/esmm_config.yaml --framework tf --precision 16-mixed
```

### 框架选择优先级

```
命令行 --framework  >  配置中的 framework 字段  >  默认 torch
```

---

## 配置文件详解

### 配置文件结构

```yaml
data:       # 数据相关（框架无关）
model:      # 模型相关（名称 + 框架相关参数，框架无关）
training:   # 训练参数（两个框架共用同一套字段）
logging:    # 日志与 checkpoint（两个框架共用）
```

### 双框架配置示例

同一份 `config/esmm_config.yaml` 同时被 torch 和 tf 使用：

```yaml
data:
  module: "rec"                  # 决定 DataModule 类型（rec/cv/nlp）
  dense_features: ["age", "income", "hour"]
  sparse_features: ["user_id", "item_id", "cate_id"]
  sparse_vocab_sizes:
    user_id: 100000
  batch_size: 4096

model:
  name: "esmm"                   # 框架各自从 registry 中查找同名模型
  embed_dim: 16
  ctr_hidden_units: [256, 128, 64]
  cvr_hidden_units: [256, 128, 64]
  dropout: 0.2

training:
  max_epochs: 10
  accelerator: "auto"            # Lightning: auto/cpu/gpu
  devices: "auto"                #   MirroredStrategy: 自动检测 GPU
  precision: "32-true"           #   mixed_float16: 混合精度
  learning_rate: 1e-3
  optimizer: "adam"

logging:
  ckpt_dir: "checkpoints"
  monitor: "val_loss"
  early_stop_patience: 5
```

**关键规则**：`model.name` 在两个框架的注册器中**分别查找同名模型**。  
torch 侧注册了 `esmm` → 用 `src/models/esmm.py` (PyTorch)  
tf 侧注册了 `esmm` → 用 `src/models_tf/esmm.py` (TensorFlow)  
两者共用同一份 config，`ctr_hidden_units`, `embed_dim` 等字段相同。

### 框架映射: 同一套参数 → 不同框架

| 配置字段 | PyTorch Lightning | TensorFlow Keras |
|----------|-------------------|------------------|
| `accelerator: "auto"` | 自动检测 GPU | 自动检测 GPU |
| `devices: 4` | `pl.Trainer(devices=4)` | `MirroredStrategy()` |
| `precision: "16-mixed"` | `Trainer(precision="16-mixed")` | `mixed_precision.set_global_policy("mixed_float16")` |
| `learning_rate: 1e-3` | `Adam(lr=1e-3)` | `AdamW(lr=1e-3)` |
| `optimizer: "adam"` | 映射到 `torch.optim.Adam` | 映射到 `keras.optimizers.AdamW` |
| `ckpt_dir: "checkpoints"` | `ModelCheckpoint(dirpath=...)` | `ModelCheckpoint(filepath=...)` |

---

## 设备管理（双框架对比）

| 场景 | PyTorch CLI | TensorFlow CLI |
|------|------------|----------------|
| CPU | `--accelerator cpu` | `--accelerator cpu` |
| 单 GPU | 默认自动 | 默认自动 |
| 单机多卡 | `--devices 4` (DDP) | `--devices 4` (MirroredStrategy) |
| 多机多卡 | `torchrun --nnodes=2 ...` | `--strategy multi_worker_mirrored` |
| 混合精度 | `--precision 16-mixed` | `--precision 16-mixed` |
| 全自动 | 默认 (不传参) | 默认 (不传参) |

### CLI 参数完整列表

```bash
--framework torch|tf    # 选择训练框架（默认 torch）
--config path           # 配置文件路径
--accelerator           # cpu / gpu / auto
--devices               # 设备数: 1, 4, auto
--precision             # 32-true, 16-mixed
--strategy              # auto, ddp, mirrored
--batch_size            # 覆盖 data.batch_size
--epochs                # 覆盖 training.max_epochs
--list_models           # 列出 torch + tf 模型
--test                  # 仅测试
--ckpt_path             # checkpoint 路径
```

---

## 扩展指南

### 添加 PyTorch 模型

`src/models/my_model.py`:
```python
from .base import BaseModel
from .registry import ModelRegistry

@ModelRegistry.register("my_model")       # ← PyTorch 注册器
class MyModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        # 读取自定义参数...

    def forward(self, x):                 # ← PyTorch 风格
        return {"pred": ...}

    def get_loss(self, preds, labels):
        return {"total_loss": ...}
```

`src/models/__init__.py` 加一行:
```python
from .my_model import MyModel
```

配置 `config/my_config.yaml`:
```yaml
model:
  name: "my_model"          # ← 与 @register("my_model") 一致
  # 模型参数...
```

运行:
```bash
python src/train.py --config config/my_config.yaml
```

### 添加 TensorFlow 模型

`src/models_tf/my_model.py`:
```python
from .base import TfBaseModel
from .registry import TfModelRegistry

@TfModelRegistry.register("my_model")     # ← TF 注册器
class MyModel(TfBaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        model_cfg = config.get("model", config)
        # 读取自定义参数...

    def call(self, inputs, training=False):  # ← TF 风格
        return {"pred": ...}

    def get_loss(self, preds, labels):
        return {"total_loss": ...}
```

`src/models_tf/__init__.py` 加一行:
```python
from .my_model import MyModel
```

配置与 PyTorch 版**共用同一份** `config/my_config.yaml`:
```yaml
model:
  name: "my_model"          # ← 与 @TfModelRegistry.register("my_model") 一致
```

运行:
```bash
python src/train.py --config config/my_config.yaml --framework tf
```

### 双框架模型命名对应

```
配置: model.name: "esmm"
        │
        ├── PyTorch 注册器: @register("esmm")      → src/models/esmm.py
        └── TF 注册器:     @TfModelRegistry.register("esmm") → src/models_tf/esmm.py
```

两个注册器是独立的，`name` 相同但实现框架不同。  
配置中 `framework: "torch"` → 查 PyTorch 注册器  
配置中 `framework: "tf"` → 查 TF 注册器

### 添加新领域（以语音 ASR 为例）

#### PyTorch 版 ASR

| 文件 | 操作 |
|------|------|
| `src/models/asr.py` | 新建 PyTorch ASR 模型 |
| `src/models/__init__.py` | `from .asr import ASR` |
| `src/data/asr_data.py` | 新建 PyTorch ASR DataModule |
| `src/data/__init__.py` | `from .asr_data import AsrDataModule` |
| `src/train.py` | `DATAMODULE_REGISTRY["asr"] = AsrDataModule` |

#### TensorFlow 版 ASR（额外几步）

| 文件 | 操作 |
|------|------|
| `src/models_tf/asr.py` | 新建 TF ASR 模型 |
| `src/models_tf/__init__.py` | `from .asr import ASR` |
| `src/framework_tf.py` | 新建 `TfAsrDataModule` 类（用 tf.data 加载音频） |

### 约束总结

| 操作 | 文件改动数 | 框架代码改动 |
|------|-----------|-------------|
| PyTorch 加模型 | 3 (`model.py`, `__init__.py`, `config.yaml`) | **0** |
| TF 加模型 | 3 (`model_tf.py`, `__init__.py`, 已有 config) | **0** |
| 双框架加同一模型 | 6 (torch 模型 + tf 模型 + 两份 init + 1 份 config) | **0** |
| 加新领域 | PyTorch: 4-5 个文件 / TF: 额外加 2 个文件 | **0** |
| 改训练策略 | 按需改 `framework/` 或 `framework_tf.py` | **1 个文件** |

---

## 依赖

```
# 基础
pyyaml               # 配置文件

# PyTorch 生态（可选：仅 torch 模式需要）
torch>=2.0.0
pytorch-lightning>=2.0.0
torchvision>=0.15.0
pandas>=1.5.0

# TensorFlow 生态（可选：仅 tf 模式需要）
tensorflow>=2.21.0

# 通用
tensorboard          # 训练可视化
```

---

## 参考

- [Entire Space Multi-Task Model (SIGIR 2018)](https://arxiv.org/abs/1804.07931)
- [TensorFlow Distributed Training](https://www.tensorflow.org/guide/distributed_training)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)
