import numpy as np
from backend import set_backend, set_seed
from batchnorm import BatchNorm2d
from matrix_ops import Conv2d
from optim_act import GELU, Swish
from residual import Conv1x1, ResidualBlock


def rel_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def check_layer_input_grad(name, layer, x, eps=1e-3):
    # 数值差分全程使用 float64：float32 前向的舍入误差会淹没 eps 级别的扰动，
    # 导致 BN / 残差块等统计量相关层的校验结果失真。
    x = x.astype(np.float64)
    out = layer.forward(x)
    dout = np.random.randn(*out.shape).astype(np.float64)
    dx_analytic = layer.backward(dout)

    dx_num = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        pos = (layer.forward(x).astype(np.float64) * dout).sum()
        x[idx] = orig - eps
        neg = (layer.forward(x).astype(np.float64) * dout).sum()
        x[idx] = orig
        dx_num[idx] = (pos - neg) / (2 * eps)
        it.iternext()

    print(f"[{name:16s}] dx 相对误差: {rel_error(dx_analytic, dx_num):.6e}")


if __name__ == "__main__":
    set_backend(use_gpu=False)
    set_seed(0)
    x = np.random.randn(2, 4, 5, 5).astype(np.float32)

    check_layer_input_grad("Conv2d (im2col)", Conv2d(4, 6, k=3, stride=1, pad=1), x.copy())
    check_layer_input_grad("Conv1x1", Conv1x1(4, 6, stride=2), x.copy())
    check_layer_input_grad("BatchNorm2d", BatchNorm2d(4), x.copy())
    check_layer_input_grad("GELU", GELU(), x.copy())
    check_layer_input_grad("Swish", Swish(), x.copy())
    check_layer_input_grad("ResidualBlock", ResidualBlock(4, 6, stride=2, act="gelu"), x.copy())
