"""
MLX 版本演示 — 同一架构模式迁移到 Apple MLX。

MLX 是 Apple 的机器学习框架，专为 Apple Silicon 设计。
  - 无 Lightning 等效框架 (MLX 更底层，类似 numpy + autograd)
  - 无内置 Trainer，需要手动写训练循环
  - 无内置多卡支持 (Apple Silicon 统一内存)
  - 注册器、配置驱动等架构模式可复用

适用场景: Apple Silicon (M1/M2/M3/M4) 上的推理或轻量训练

用法:
    python demo/mlx_demo.py --list_models
    python demo/mlx_demo.py
"""

import os, sys, yaml, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


# ═══════════════════════════════════════════════════
# 1. 注册器 (框架无关，模式与 PyTorch 版完全一致)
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
# 2. MLP 模型 (MLX 版)
# ═══════════════════════════════════════════════════
# 映射: torch.nn.Module  → mlx.nn.Module
#       torch.nn.Linear  → mlx.nn.Linear
#       torch.relu       → nn.relu
#       torch.Tensor     → mx.array

@register("mlp")
class MLP(nn.Module):
    """多层感知机 (MLX 版)。"""
    def __init__(self, config):
        super().__init__()
        model_cfg = config.get("model", config)
        hidden_units = model_cfg.get("mlp_hidden_units", [128, 64])
        dropout = model_cfg.get("mlp_dropout", 0.2)
        input_dim = 3  # 简化: 3 个 dense 特征

        layers = []
        in_dim = input_dim
        for u in hidden_units:
            layers.append(nn.Linear(in_dim, u))
            layers.append(nn.ReLU())
            in_dim = u
        layers.append(nn.Linear(in_dim, 1))

        self.layers = layers
        self.dropout_prob = dropout

    def __call__(self, x):
        """前向传播 (MLX 用 __call__ 而非 forward)。"""
        h = x
        for layer in self.layers:
            h = layer(h)
        return mx.sigmoid(h)


# ═══════════════════════════════════════════════════
# 3. 训练循环 (MLX 无内置 Trainer，手动实现)
# ═══════════════════════════════════════════════════

def loss_fn(model, x, y):
    preds = model(x)
    return nn.losses.binary_cross_entropy(preds, y)


def train_mlx(model, config):
    """手动训练循环 — 等效 Lightning Trainer.fit()。

    MLX 没有 Keras 的 model.fit() 或 Lightning 的 Trainer。
    这是 MLX 生态的标准做法: 手动写循环。
    """
    train_cfg = config.get("training", config)
    epochs = train_cfg.get("max_epochs", 5)
    lr = float(train_cfg.get("learning_rate", 1e-3))
    batch_size = 128  # MLX demo 使用固定 batch_size

    optimizer = optim.Adam(learning_rate=lr)

    # 合成数据 (演示用)
    mx.random.seed(42)
    num_samples = 1000
    X = mx.random.uniform(shape=(num_samples, 3))
    y = mx.random.uniform(shape=(num_samples, 1)) > 0.5
    y = y.astype(mx.float32)

    num_batches = num_samples // batch_size

    def step_fn(x_batch, y_batch):
        loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
        loss, grads = loss_and_grad_fn(model, x_batch, y_batch)
        optimizer.update(model, grads)
        return loss

    print(f"[MLX Trainer] 开始训练 {epochs} epochs...")
    print(f"  | 无内置 Trainer | 手动循环 | batch_size={batch_size}")
    print(f"  | Apple Silicon 统一内存 | 无需多卡配置")
    print()

    for epoch in range(epochs):
        total_loss = 0.0
        start = time.time()

        for i in range(num_batches):
            x_batch = X[i * batch_size : (i + 1) * batch_size]
            y_batch = y[i * batch_size : (i + 1) * batch_size]
            loss = step_fn(x_batch, y_batch)
            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start
        print(f"  Epoch {epoch+1:2d}/{epochs} | loss={avg_loss:.4f} | {elapsed:.2f}s")

    return model


# ═══════════════════════════════════════════════════
# 4. CLI 入口
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="MLX 版训练演示")
    parser.add_argument("--list_models", action="store_true", help="列出模型")
    parser.add_argument("--config", default="mlp", help="模型名称")
    args = parser.parse_args()

    if args.list_models:
        print("已注册模型 (MLX 版):")
        for name in MODEL_REGISTRY:
            print(f"  [{name}] -> {MODEL_REGISTRY[name].__name__}")
        return

    # 读取原 PyTorch 的配置 (model 字段可复用)
    config_paths = {
        "mlp": "config/mlp_config.yaml",
    }
    with open(config_paths.get(args.config, "config/mlp_config.yaml")) as f:
        config = yaml.safe_load(f)

    model_name = config["model"]["name"]
    print(f"[MLX] 构建模型: {model_name}")
    model = build_model(model_name, config)

    # 训练
    train_mlx(model, config)

    print("\n[MLX] 训练完成。")


if __name__ == "__main__":
    main()
