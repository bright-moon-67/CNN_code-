from backend import xp
from batchnorm import BatchNorm2d
from graph.module import Module, Parameter, Sequential
from matrix_ops import AvgPool2d, Conv2d
from optim_act import get_activation


class Conv1x1(Module):
    """专用无滑窗展开的 1x1 点卷积层，直接通过通道矩阵乘法完成升降维。"""

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.in_c, self.out_c = in_c, out_c
        self.stride = stride

        scale = (2.0 / in_c) ** 0.5
        self.W = Parameter((xp.random.randn(out_c, in_c) * scale).astype(xp.float32), decay=True) #Parameter 包装为可训练参数，decay=True 表示该参数会受到权重衰减的影响。
        self.b = Parameter(xp.zeros(out_c, dtype=xp.float32), decay=False) # 每个输出通道对应一个偏置  卷积层的总可训练参数数量为 in_c * out_c + out_c，其中 in_c * out_c 是权重参数的数量，out_c 是偏置参数的数量。 

    def forward(self, x):
        self.x_shape = x.shape
        x_sub = x[:, :, :: self.stride, :: self.stride] #下采样 所有 batch、所有通道、按 stride 间隔采样、按 stride 间隔采样
        N, _, H_out, W_out = x_sub.shape

        self.x_2d = x_sub.transpose(0, 2, 3, 1).reshape(-1, self.in_c) #1×1 卷积需要对同一个空间位置的所有通道进行矩阵乘法，所以需要让每个空间位置对应一个完整的通道向量
        out = self.x_2d @ self.W.data.T + self.b.data   #所有样本都依次排列
        self.last_out = out.reshape(N, H_out, W_out, self.out_c).transpose(0, 3, 1, 2) 
        return self.last_out

    def backward(self, dout):    #反求每个输入位置的梯度 输出结果大小应有in_c个通道，且与输入x的形状一致
        self.last_grad = dout
        N, _, H_out, W_out = dout.shape
        dout_2d = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_c)

        self.W.grad = dout_2d.T @ self.x_2d  #self.x_2d 来自 forward，保存了输入的 2D 展开形式，用于计算梯度 带self对象的可以在不同函数之间传递
        self.b.grad = dout_2d.sum(axis=0)
        dx_sub = (dout_2d @ self.W.data).reshape(N, H_out, W_out, self.in_c).transpose(0, 3, 1, 2)
        self.x_2d = None

        if self.stride == 1:
            return dx_sub
        dx = xp.zeros(self.x_shape, dtype=dout.dtype)
        dx[:, :, :: self.stride, :: self.stride] = dx_sub
        return dx


class ResidualBlock(Module):
    """残差连接块：y = Act(F(x) + Shortcut(x))，通道或尺寸变化时自动启用 1x1 卷积投影分支。"""

    def __init__(
        self, in_c, out_c, stride=1, act="gelu", *, avg_downsample=False,
        zero_init_residual=False, bn_momentum=0.1,
    ):
        super().__init__()
        last_bn = BatchNorm2d(out_c, momentum=bn_momentum)
        if zero_init_residual:
            last_bn.gamma.data.fill(0)
        self.main = Sequential([
            Conv2d(in_c, out_c, k=3, stride=stride, pad=1),
            BatchNorm2d(out_c, momentum=bn_momentum),
            get_activation(act),
            Conv2d(out_c, out_c, k=3, stride=1, pad=1),
            last_bn,
        ])
        self.shortcut = None
        if stride != 1 or in_c != out_c:
            layers = []
            shortcut_stride = stride
            if stride == 2 and avg_downsample:
                layers.append(AvgPool2d(k=2, stride=2, ceil_mode=True))
                shortcut_stride = 1
            layers.extend([
                Conv1x1(in_c, out_c, stride=shortcut_stride),
                BatchNorm2d(out_c, momentum=bn_momentum),
            ])
            self.shortcut = Sequential(layers)
        self.out_act = get_activation(act)

    def forward(self, x):
        identity = self.shortcut.forward(x) if self.shortcut else x
        return self.out_act.forward(self.main.forward(x) + identity)

    def backward(self, dout):
        d_sum = self.out_act.backward(dout) # 从out_act开始反向传播，计算激活函数
        dx_main = self.main.backward(d_sum) # 将 d_sum 传递给主分支 main
        dx_short = self.shortcut.backward(d_sum) if self.shortcut else d_sum  # 如果存在 shortcut 分支，则将 d_sum 传递给 shortcut 分支进行反向传播；否则，直接将 d_sum 作为 dx_short。 因为dx/x = 1
        return dx_main + dx_short
