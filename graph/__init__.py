from graph.module import Module, Parameter, Sequential

# build_model / load_config 采用延迟导入（PEP 562），避免与 batchnorm 包形成循环导入：
# batchnorm.bn2d 依赖 graph.module，而 graph.builder 又依赖 batchnorm。
_LAZY_ATTRS = ("build_model", "load_config")


def __getattr__(name):
    if name in _LAZY_ATTRS:
        from graph import builder

        return getattr(builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
