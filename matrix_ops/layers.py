from backend import xp
from graph.module import Module, Parameter
from matrix_ops.im2col import col2im, im2col


class Conv2d(Module):
    """基于 im2col + GEMM 矩阵乘法加速的二维卷积层（Kaiming 初始化）。"""

    def __init__(self, in_c, out_c, k=3, stride=1, pad=1):
        super().__init__()
        self.in_c, self.out_c = in_c, out_c
        self.kh = self.kw = k
        self.stride, self.pad = stride, pad

        scale = (2.0 / (in_c * k * k)) ** 0.5 #用于kaiming初始化权重，确保在前向传播时，输出的方差不会因为层数的增加而爆炸或消失。scale = sqrt(2 / fan_in)，其中 fan_in 是输入通道数乘以卷积核的大小。
        w = (xp.random.randn(out_c, in_c, k, k) * scale).astype(xp.float32)   # cols的三维度输入通道数 in_c，卷积核的高 k，卷积核的宽 k。卷积核的形状为 (out_c, in_c, k, k)，其中 out_c 是输出通道数，in_c 是输入通道数，k 是卷积核的大小。
        b = xp.zeros(out_c, dtype=xp.float32)
        self.W = Parameter(w, decay=True)
        self.b = Parameter(b, decay=False)

    def forward(self, x):
        N, _, H, W = x.shape
        out_h = (H + 2 * self.pad - self.kh) // self.stride + 1
        out_w = (W + 2 * self.pad - self.kw) // self.stride + 1

        self.x_shape = x.shape
        self.cols = im2col(x, self.kh, self.kw, self.stride, self.pad)
        out = self.cols @ self.W.data.reshape(self.out_c, -1).T + self.b.data
        self.last_out = out.reshape(N, out_h, out_w, self.out_c).transpose(0, 3, 1, 2)
        return self.last_out

    def backward(self, dout):
        self.last_grad = dout   #保存当前层收到的输出梯度  结果对当前层的梯度L=dout  L/Y=G这里的G=dout_flat
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_c)  #与前向传播中的 out 矩阵形状保持一致  
        self.W.grad = (dout_flat.T @ self.cols).reshape(self.W.data.shape) #使每个卷积核参数都拥有自己的梯度值
        self.b.grad = dout_flat.sum(axis=0)  #每个偏置参数的梯度是其对应输出单元的梯度之和

        dcols = dout_flat @ self.W.data.reshape(self.out_c, -1)
        dx = col2im(dcols, self.x_shape, self.kh, self.kw, self.stride, self.pad)#还原梯度
        self.cols = None
        return dx


class MaxPool2d(Module):
    """基于 im2col 向量化的二维最大池化层。"""

    def __init__(self, k=2, stride=2):
        super().__init__()
        self.kh = self.kw = k
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H - self.kh) // self.stride + 1
        out_w = (W - self.kw) // self.stride + 1

        self.x_shape = x.shape
        cols = im2col(x.reshape(N * C, 1, H, W), self.kh, self.kw, self.stride, 0)  #每一行只包含一个池化窗口中的C*k*k个像素(C=1)  (N*C*out_h*out_w, kh*kw)
        self.argmax = xp.argmax(cols, axis=1)  # 找出每一行中最大值的索引，返回一个一维数组，长度为 N*C*out_h*out_w。每个元素表示对应池化窗口中最大值的位置索引。
        out = cols[xp.arange(self.argmax.size), self.argmax] # 取出每一行中最大值，返回一个一维数组，长度为 N*C*out_h*out_w。每个元素就是对应池化窗口中的最大值。
        return out.reshape(N, C, out_h, out_w)

    def backward(self, dout):
        N, C, H, W = self.x_shape
        dout_flat = dout.reshape(-1)
        dcols = xp.zeros((dout_flat.size, self.kh * self.kw), dtype=dout.dtype)
        dcols[xp.arange(dout_flat.size), self.argmax] = dout_flat
        dx = col2im(dcols, (N * C, 1, H, W), self.kh, self.kw, self.stride, 0)
        self.argmax = None
        return dx.reshape(N, C, H, W)


class AvgPool2d(Module):
    """基于 im2col 向量化的二维平均池化层。"""

    def __init__(self, k=2, stride=2, *, ceil_mode=False):
        super().__init__()
        self.kh = self.kw = k
        self.stride = stride
        self.ceil_mode = ceil_mode

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H - self.kh) // self.stride + 1
        out_w = (W - self.kw) // self.stride + 1

        self.x_shape = x.shape
        self.valid_area = None
        if self.ceil_mode:
            out_h = min((H - self.kh + self.stride - 1) // self.stride, (H - 1) // self.stride) + 1
            out_w = min((W - self.kw + self.stride - 1) // self.stride, (W - 1) // self.stride) + 1
            pad_h = max(0, (out_h - 1) * self.stride + self.kh - H)
            pad_w = max(0, (out_w - 1) * self.stride + self.kw - W)
            if pad_h or pad_w:
                # Keep partial edge windows without counting padded pixels in the mean.
                x = xp.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)))
                heights = xp.minimum(self.kh, H - xp.arange(out_h) * self.stride)
                widths = xp.minimum(self.kw, W - xp.arange(out_w) * self.stride)
                self.valid_area = (heights[:, None] * widths).astype(xp.float32)

        self.pool_shape = (N * C, 1, *x.shape[2:])
        cols = im2col(x.reshape(self.pool_shape), self.kh, self.kw, self.stride, 0)
        if self.valid_area is not None:
            return cols.sum(axis=1).reshape(N, C, out_h, out_w) / self.valid_area
        return cols.mean(axis=1).reshape(N, C, out_h, out_w)

    def backward(self, dout):
        N, C, H, W = self.x_shape
        area = self.kh * self.kw
        divisor = xp.float32(area) if self.valid_area is None else self.valid_area
        dcols = xp.repeat((dout / divisor).reshape(-1, 1), area, axis=1)
        dx = col2im(dcols, self.pool_shape, self.kh, self.kw, self.stride, 0)
        return dx.reshape(N, C, *self.pool_shape[2:])[:, :, :H, :W]


class GlobalAvgPool2d(Module):
    """全局平均池化层：(N, C, H, W) -> (N, C)。"""

    def forward(self, x):
        self.x_shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout):
        _, _, H, W = self.x_shape
        scale = xp.float32(1.0 / (H * W))
        return dout[:, :, None, None] * xp.ones(self.x_shape, dtype=dout.dtype) * scale


class Flatten(Module):
    def forward(self, x):
        self.x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.x_shape)


class Dropout(Module):
    def __init__(self, p=0.2):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0.0:
            return x
        keep = xp.float32(1.0 - self.p)
        self.mask = (xp.random.rand(*x.shape) < keep).astype(xp.float32) / keep
        return x * self.mask

    def backward(self, dout):
        if not self.training or self.p <= 0.0:
            return dout
        dx = dout * self.mask
        self.mask = None
        return dx


class Linear(Module):
    """全连接层（Kaiming 初始化）。"""

    def __init__(self, in_f, out_f):
        super().__init__()
        scale = (2.0 / in_f) ** 0.5
        self.W = Parameter((xp.random.randn(in_f, out_f) * scale).astype(xp.float32), decay=True)
        self.b = Parameter(xp.zeros(out_f, dtype=xp.float32), decay=False)

    def forward(self, x):
        self.x = x
        return x @ self.W.data + self.b.data

    def backward(self, dout):
        self.W.grad = self.x.T @ dout
        self.b.grad = dout.sum(axis=0)
        dx = dout @ self.W.data.T
        self.x = None
        return dx
