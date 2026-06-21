"""
ModelRegistry — 注册器模式，用于统一管理和获取模型类。

用法:
    @ModelRegistry.register("esmm")
    class ESMM(BaseModel):
        ...

    # 获取模型类
    model_cls = ModelRegistry.get("esmm")
    model = model_cls(config)
"""

from typing import Dict, Type, Optional
from .base import BaseModel


class ModelRegistry:
    """模型注册器，管理所有可用的推荐模型。"""

    _registry: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str) -> callable:
        """装饰器：将模型类注册到注册表中。

        Args:
            name: 模型注册名称（全局唯一）

        Returns:
            装饰器函数
        """
        def decorator(model_cls: Type[BaseModel]) -> Type[BaseModel]:
            if not issubclass(model_cls, BaseModel):
                raise TypeError(
                    f"只能注册 BaseModel 的子类，{model_cls.__name__} 不是 BaseModel 的子类"
                )
            if name in cls._registry:
                raise KeyError(f"模型 '{name}' 已被注册，请勿重复注册")
            cls._registry[name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        """根据名称获取已注册的模型类。

        Args:
            name: 模型注册名称

        Returns:
            模型类

        Raises:
            KeyError: 当模型未注册时抛出
        """
        if name not in cls._registry:
            raise KeyError(
                f"模型 '{name}' 未注册。已注册模型: {list(cls._registry.keys())}"
            )
        return cls._registry[name]

    @classmethod
    def list_models(cls) -> Dict[str, str]:
        """列出所有已注册的模型。

        Returns:
            {名称: 模型类名} 的字典
        """
        return {name: cls_.__name__ for name, cls_ in cls._registry.items()}

    @classmethod
    def build_model(cls, name: str, config: dict, **kwargs) -> BaseModel:
        """根据名称构建模型实例。

        Args:
            name: 模型注册名称
            config: 配置字典
            **kwargs: 传递给模型构造函数的额外参数

        Returns:
            模型实例
        """
        model_cls = cls.get(name)
        return model_cls(config, **kwargs)
