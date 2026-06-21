"""
TfModelRegistry — TensorFlow 模型注册器。

与 PyTorch 的 ModelRegistry 结构完全一致，只是注册的模型继承 TfBaseModel (keras.Model)。
"""

from typing import Dict, Type
from .base import TfBaseModel


class TfModelRegistry:
    """TensorFlow 模型注册器。"""

    _registry: Dict[str, Type[TfBaseModel]] = {}

    @classmethod
    def register(cls, name: str) -> callable:
        def decorator(model_cls: Type[TfBaseModel]) -> Type[TfBaseModel]:
            if not issubclass(model_cls, TfBaseModel):
                raise TypeError(
                    f"只能注册 TfBaseModel 的子类，{model_cls.__name__} 不是"
                )
            if name in cls._registry:
                raise KeyError(f"TF 模型 '{name}' 已被注册")
            cls._registry[name] = model_cls
            return model_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> Type[TfBaseModel]:
        if name not in cls._registry:
            raise KeyError(
                f"TF 模型 '{name}' 未注册。可选: {list(cls._registry.keys())}"
            )
        return cls._registry[name]

    @classmethod
    def list_models(cls) -> Dict[str, str]:
        return {name: cls_.__name__ for name, cls_ in cls._registry.items()}

    @classmethod
    def build_model(cls, name: str, config: dict) -> TfBaseModel:
        model_cls = cls.get(name)
        return model_cls(config)
