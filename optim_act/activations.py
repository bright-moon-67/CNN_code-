from backend import xp
from graph.module import Module


#dout 是从后一层传过来的梯度，dx 是当前层计算后传给前一层的梯度

# x 当前层的输入
# dout 损失函数对当前层输出 y 的梯度
# dx 损失函数对当前层输入 x 的梯度
# dx = dout * f'(x)  用于梯度的传播
# 更新参数是dout/dw


class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0  #生成掩码 数组 如[False, False, False, True, True]
        return xp.where(self.mask, x, xp.float32(0.0))
        # where(condition, x, y) 函数根据 condition 的布尔值选择返回 x 或 y 中的元素。对于每个位置，如果 condition 为 True，则返回 x 中对应位置的元素；如果 condition 为 False，则返回 y 中对应位置的元素。
        # 这里如果使用if - else语句会导致无法进行向量化操作，效率低下。使用where函数可以在整个数组上进行操作，提高计算效率。
    def backward(self, dout):
        dx = xp.where(self.mask, dout, xp.float32(0.0)) # 根据掩码选择导数 等价于dx = dout * self.mask
        self.mask = None  
        return dx


class LeakyReLU(Module):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = xp.float32(alpha)
        # alpha 是负斜率

    def forward(self, x):
        self.mask = x > 0
        return xp.where(self.mask, x, self.alpha * x)

    def backward(self, dout):
        dx = xp.where(self.mask, dout, self.alpha * dout)
        self.mask = None
        return dx


class Swish(Module):
    """Swish / SiLU: f(x) = x * sigmoid(x)"""

    def forward(self, x):
        self.sig = 1.0 / (1.0 + xp.exp(-xp.clip(x, -50.0, 50.0)))
        self.out = x * self.sig
        return self.out   # 这里的x是输入的张量 所有操作都是张量进行

    def backward(self, dout):
        dx = dout * (self.sig + self.out * (1.0 - self.sig))
        self.sig = self.out = None
        return dx


class GELU(Module):
    """GELU (Tanh 解析近似): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))"""

    def forward(self, x):
        self.x = x
        k = xp.float32(0.7978845608)
        c = xp.float32(0.044715)
        self.t = xp.tanh(k * (x + c * x * x * x))
        return xp.float32(0.5) * x * (xp.float32(1.0) + self.t)

    def backward(self, dout):
        x, t = self.x, self.t
        k = xp.float32(0.7978845608)
        c3 = xp.float32(3.0 * 0.044715)
        dt = (xp.float32(1.0) - t * t) * k * (xp.float32(1.0) + c3 * x * x)
        dx = dout * (xp.float32(0.5) * (xp.float32(1.0) + t) + xp.float32(0.5) * x * dt)
        self.x = self.t = None
        return dx


ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "swish": Swish,
    "gelu": GELU,
}


def get_activation(name):
    return ACTIVATIONS[name.lower()]()
