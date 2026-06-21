# 多框架 Demo

演示同一套架构模式（注册器 + 配置驱动 + 三层分离）在三个不同框架下的实现。

## 文件

| 文件 | 框架 | Lightning 等效 | 状态 |
|------|------|---------------|------|
| `tf_demo.py` | TensorFlow + Keras 3 | `model.fit()` + `MirroredStrategy` | ✅ 结构完整 |
| `mlx_demo.py` | Apple MLX | 手动循环（MLX 无 Trainer） | ✅ 可运行 |

## 运行

```bash
# TF: 列出模型
python demo/tf_demo.py --list_models

# MLX: 列出模型
python demo/mlx_demo.py --list_models

# MLX: 训练 (合成数据)
python demo/mlx_demo.py
```
