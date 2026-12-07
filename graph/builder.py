import json
import yaml

from batchnorm import BatchNorm2d
from graph.module import Sequential
from matrix_ops import (
    AvgPool2d,
    Conv2d,
    Dropout,
    Flatten,
    GlobalAvgPool2d,
    Linear,
    MaxPool2d,
)
from optim_act import get_activation
from residual import Conv1x1, ResidualBlock


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f) if path.endswith(".json") else yaml.safe_load(f)


def build_model(cfg):
    """根据 JSON/YAML 配置字典动态拼装任意层数、通道数与激活函数的 CNN 计算图。"""
    default_act = cfg.get("default_activation", "gelu")
    bn_momentum = cfg.get("bn_momentum", 0.1)
    avg_downsample = cfg.get("avg_downsample", False)
    zero_init_residual = cfg.get("zero_init_residual", False)
    layers = []

    for spec in cfg["layers"]:
        t = spec["type"].lower()
        if t == "conv2d":
            layers.append(Conv2d(spec["in_c"], spec["out_c"], spec.get("k", 3), spec.get("stride", 1), spec.get("pad", 1)))
        elif t == "conv1x1":
            layers.append(Conv1x1(spec["in_c"], spec["out_c"], spec.get("stride", 1)))
        elif t == "batchnorm2d":
            layers.append(BatchNorm2d(spec["c"], momentum=bn_momentum))
        elif t == "activation":
            layers.append(get_activation(spec.get("name", default_act)))
        elif t == "resblock":
            layers.append(ResidualBlock(
                spec["in_c"],
                spec["out_c"],
                spec.get("stride", 1),
                spec.get("act", default_act),
                avg_downsample=avg_downsample,
                zero_init_residual=zero_init_residual,
                bn_momentum=bn_momentum,
            ))
        elif t == "maxpool2d":
            layers.append(MaxPool2d(spec.get("k", 2), spec.get("stride", 2)))
        elif t == "avgpool2d":
            layers.append(AvgPool2d(spec.get("k", 2), spec.get("stride", 2)))
        elif t == "global_avgpool":
            layers.append(GlobalAvgPool2d())
        elif t == "flatten":
            layers.append(Flatten())
        elif t == "dropout":
            layers.append(Dropout(spec.get("p", 0.2)))
        elif t == "linear":
            layers.append(Linear(spec["in_f"], spec["out_f"]))

    return Sequential(layers)
