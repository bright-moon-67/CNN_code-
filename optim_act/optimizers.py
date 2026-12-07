import math
from backend import xp


class CrossEntropyLoss:
    """数值稳定的 Softmax + 交叉熵损失及其解析梯度。"""

    def __init__(self, label_smoothing=0.0):
        if not 0.0 <= label_smoothing <= 1.0:
            raise ValueError("label_smoothing must be in [0, 1]")
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        self.targets = targets
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_s = xp.exp(shifted)
        normalizer = exp_s.sum(axis=1, keepdims=True)
        self.probs = exp_s / normalizer
        log_probs = shifted - xp.log(normalizer)

        eps = self.label_smoothing
        true_class_loss = -log_probs[xp.arange(logits.shape[0]), targets].mean()
        if eps == 0.0:
            return float(true_class_loss)
        return float((1.0 - eps) * true_class_loss - eps * log_probs.mean())

    def backward(self):
        n_samples, n_classes = self.probs.shape
        eps = self.label_smoothing
        dlogits = self.probs - eps / n_classes
        dlogits[xp.arange(n_samples), self.targets] -= 1.0 - eps
        return dlogits / xp.float32(n_samples)


class SGD:
    """带动量与权重衰减的随机梯度下降优化器。"""

    def __init__(self, params, lr=1e-2, momentum=0.9, weight_decay=1e-4):
        self.params = params
        self.lr = lr
        self.momentum = momentum #表示每次更新时保留上一次速度的weight_decay
        self.wd = weight_decay  
        self.v = [xp.zeros_like(p.data) for p in params]  #用来保存历史更新速度

    def step(self):  # 执行一步更新
        for i, p in enumerate(self.params):
            g = p.grad + (self.wd * p.data if p.decay else 0.0)  #梯度 相当于损失函数加了一个 L2正则项  weight_decay是正则化系数，求导
            self.v[i] = self.momentum * self.v[i] - self.lr * g # 动量更新 
            p.data += self.v[i]   # p = p - lr * g + mv 如果 momentum = 0，则 p = p - lr * g  # 更新参数


class AdamW:
    """解耦权重衰减的自适应矩估计优化器 (AdamW)。"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [xp.zeros_like(p.data) for p in params]
        self.v = [xp.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for i, p in enumerate(self.params):
            g = p.grad
            if p.decay and self.wd > 0.0:
                p.data -= self.lr * self.wd * p.data # AdamW 中的解耦权重衰减。衰减直接作用在 p.data 上，后面的动量和梯度平方平均仍用 p.grad 计算。

            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g   # 动量项是历史梯度的一个加权，越远的梯度权重越小，当前梯度权重最大
            # 梯度方向持续一致时，利用动量加速前进。梯度方向反复变化时，减小震荡。
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            # 梯度平方的指数加权平均，类似于 RMSProp，能自适应调整每个参数的学习率。历史梯度平方越大，说明该参数的梯度波动较大，学习率会相应减小；历史梯度平方越小，说明该参数的梯度波动较小，学习率会相应增大。

            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p.data -= self.lr * m_hat / (xp.sqrt(v_hat) + self.eps)


class CosineAnnealingLR:
    """余弦退火学习率调度器，可选线性预热。"""

    def __init__(self, optimizer, max_epochs, min_lr=1e-5, *, warmup_epochs=0):
        if not 0 <= warmup_epochs < max_epochs:
            raise ValueError("warmup_epochs must be in [0, max_epochs)")
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            self.opt.lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            cosine_start = max(0, self.warmup_epochs - 1)
            angle = math.pi * (epoch - cosine_start) / (self.max_epochs - cosine_start)
            cos_val = math.cos(angle)
            self.opt.lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + cos_val)
        return self.opt.lr
