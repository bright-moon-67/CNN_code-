from backend import xp
from graph.module import Module, Parameter


class BatchNorm2d(Module):
    """手推二维批归一化层：沿 (N, H, W) 归一化并推导解析反向梯度。"""

    def __init__(self, c, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum #运行均值和方差的更新系数 c是通道数

        self.gamma = Parameter(xp.ones((1, c, 1, 1), dtype=xp.float32), decay=False)  #gamma和beta可学习的系数
        self.beta = Parameter(xp.zeros((1, c, 1, 1), dtype=xp.float32), decay=False)
 
        self.running_mean = xp.zeros((1, c, 1, 1), dtype=xp.float32) #运行均值保存训练过程中不断更新的均值，用于模型推理阶段。
        self.running_var = xp.ones((1, c, 1, 1), dtype=xp.float32)  #训练过程中不断更新的运行方差
        # 因为推理时通常没有一个完整的训练 Batch 可以用来计算均值，因此需要使用训练阶段积累的统计量。


    def forward(self, x):
        self._forward_training = self.training
        if self._forward_training:
            mean = x.mean(axis=(0, 2, 3), keepdims=True)  # 1/NHW * sum(x)  沿着 (N, H, W) 维度计算均值，保持通道维度不变 每个通道得到一个独立的均值
            xc = x - mean
            var = (xc * xc).mean(axis=(0, 2, 3), keepdims=True)

            self.std_inv = 1.0 / xp.sqrt(var + xp.float32(self.eps))  # 标准差的倒数
            self.x_hat = xc * self.std_inv #归一化后的输出  x_hat = (x - mean) / sqrt(var + eps)

            m = self.momentum
            self.running_mean = (1.0 - m) * self.running_mean + m * mean    # 指数移动平均更新运行均值  
            self.running_var = (1.0 - m) * self.running_var + m * var  # 指数移动平均更新运行方差
            return self.gamma.data * self.x_hat + self.beta.data
        # 使用运行均值和方差进行归一化，适用于推理阶段
        std = xp.sqrt(self.running_var + xp.float32(self.eps))
        self.std_inv = 1.0 / std
        self.x_hat = (x - self.running_mean) / std
        return self.gamma.data * self.x_hat + self.beta.data

    def backward(self, dout):
        self.beta.grad = dout.sum(axis=(0, 2, 3), keepdims=True)
        self.gamma.grad = (dout * self.x_hat).sum(axis=(0, 2, 3), keepdims=True)
        # 需要求出三个梯度：dx、dgamma、dbeta。dout是损失函数对当前层输出的梯度，dx是损失函数对当前层输入的梯度，dgamma和dbeta是损失函数对gamma和beta的梯度。
        dx_hat = dout * self.gamma.data
        if self._forward_training:
            M = xp.float32(dout.shape[0] * dout.shape[2] * dout.shape[3])
            dx = (self.std_inv / M) * (
                M * dx_hat
                - dx_hat.sum(axis=(0, 2, 3), keepdims=True)
                - self.x_hat * (dx_hat * self.x_hat).sum(axis=(0, 2, 3), keepdims=True)
            )
        else:
            dx = dx_hat * self.std_inv
        self.x_hat = None
        return dx
