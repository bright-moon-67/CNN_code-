import numpy as np
from backend import to_cpu, to_device, xp


class Parameter:
    """可训练参数封装，绑定权重张量与其反向梯度。"""
    '''神经网络中的权重 W、偏置 b，以及其他需要通过梯度下降进行更新的参数，都可以使用这个类进行封装。'''

    def __init__(self, data, decay=True):
        self.data = data #权重张量，通常是一个 NumPy 数组或 CuPy 数组，表示参数的初始值。
        self.grad = None #初始化梯度，初始化时没有梯度信息，因此 grad 被设置为 None。训练过程中，反向传播会计算梯度，并将其存储在 grad 属性中。
        self.decay = decay #权重衰减一个主要思路是对模型的权重参数施加 L2 正则化，以防止过拟合。decay 参数用于指示该参数是否参与权重衰减，默认为 True，表示该参数会受到权重衰减的影响。
        #简单来讲，让参数变得更小，使得模型对输入数据的敏感度降低，从而提高模型的泛化能力。
    # 例如 w = Parameter(np.array([1.0, 2.0, 3.0]))
    # 其中 data 是一个 NumPy 数组，表示权重的初始值。decay 参数表示是否对该参数进行权重衰减（L2 正则化），默认为 True。
    # w.data -= learning_rate * w.grad

class Module:
    """模块化计算图节点基类，统一管理前向、反向、训练模式与参数遍历。"""
    '''所有的神经网络层（如卷积层、全连接层、激活函数等）都可以继承这个基类，并实现 forward 和 backward 方法。'''
    '''Module 类提供了一个统一的接口，使得不同类型的层可以以一致的方式进行前向传播和反向传播。'''
    '''此外，Module 类还提供了管理训练模式（train/eval）、参数遍历和保存/加载模型等功能。'''
    '''例如class Linear(Module)、class Linear(Module)'''
    def __init__(self):
        self.training = True  #给当前模块创建一个名为 training 的属性，默认处于训练模式 另外一个主要是eval模式，表示模型在推理阶段使用。训练模式下，某些层（如 Dropout、BatchNorm）会有不同的行为，而在 eval 模式下，它们会表现为固定的行为。

    def forward(self, x):
        raise NotImplementedError  # 由具体的子类实现前向传播逻辑，计算输入 x 的输出。
        # 在子类中重写，子类对象调用方法时，会优先执行子类自己的方法，而不是父类的方法
        # 如果想在重写时调用父类的方法，可以使用 super() 函数。
    def backward(self, dout):  #dout 是上一层传递下来的梯度，表示当前层的输出对损失函数的梯度。backward 方法的主要任务是计算当前层的输入对损失函数的梯度，并将其返回给上一层。
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)
    #魔术方法作用是让一个对象可以像普通函数一样被调用 例如原来是y = relu.forward(x)
    #定义了 __call__ 方法后，就可以直接使用 y = relu(x) 来调用 relu 对象，从而简化了代码的书写，提高了可读性。
    # relu(x) - > relu.__call__(x) - > relu.forward(x)
    # output = model(x) 即 output = model.forward(x)

    '''把所有模块设置为训练模式或评估模式，递归地应用于所有子模块。children'''
    def train(self, mode=True):
        self.training = mode
        for m in self.children():
            m.train(mode)
        return self

    def eval(self):
        return self.train(False)


    '''Module 类的模块与参数管理'''
    def children(self):
        '''查找直接子模块'''
        mods = []
        for v in self.__dict__.values():  #  Python 实例可以通过 __dict__ 查看自己存储的实例属性
            if isinstance(v, Module):
                mods.append(v)
            elif isinstance(v, (list, tuple)):
                mods.extend(item for item in v if isinstance(item, Module))
                #遍历列表或元组中的所有元素。判断每个元素是否属于 Module。如果属于，就加入 mods。
        return mods

    def parameters(self):
        # 返回当前模块及其所有子模块的可训练参数列表。
        params = [v for v in self.__dict__.values() if isinstance(v, Parameter)]
        for m in self.children():
            params.extend(m.parameters())
        return params

    def buffers(self):
        # 返回当前模块及其所有子模块的缓冲区列表。缓冲区通常用于存储在训练过程中需要保留但不参与梯度计算的状态信息，例如 BatchNorm 层的均值和方差。
        # 它们通常通过训练过程中各批次的统计量进行滑动更新，而不是使用反向传播进行更新
        bufs = []
        for k in ("running_mean", "running_var"):
            if hasattr(self, k): #hasattr() 是 Python 内置函数，用于判断对象是否拥有某个属性
                bufs.append((self, k))
        for m in self.children():
            bufs.extend(m.buffers())
        return bufs

    '''Module 类的模型保存与加载'''
    def save(self, path):
        arrays = {}
        for i, p in enumerate(self.parameters()):
            arrays[f"p_{i}"] = to_cpu(p.data) # p.data获取权重数据，to_cpu转到CPU，存入字典，f"p_{i}"生成键
        for i, (obj, name) in enumerate(self.buffers()):
            arrays[f"b_{i}"] = to_cpu(getattr(obj, name))
        np.savez(path, **arrays)  #使用 NumPy 将多个数组保存到同一个 .npz 文件中。 **arrays 是 Python 的字典解包语法


    
    def load(self, path):
        '''从指定路径加载模型参数和缓冲区状态。'''
        ckpt = np.load(path)
        for i, p in enumerate(self.parameters()):
            p.data = to_device(ckpt[f"p_{i}"], xp.float32)
        for i, (obj, name) in enumerate(self.buffers()):
            setattr(obj, name, to_device(ckpt[f"b_{i}"], xp.float32))


class Sequential(Module): #Sequential继承Module
    """顺序计算图容器，正向依次传播，反向逆序链式求导。"""

    def __init__(self, layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x) #这里的layer.forward(x)和forward(self, x)不是同一个函数，前者是调用子模块Module的前向传播方法，后者是调用当前模块的前向传播方法。
        return x
    # 例如：network.backward()调用的是整个网络的反向传播
    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout
    # 对Module类的子类Sequential进行反向传播时，首先将输入的梯度 dout 传递给最后一层，然后依次将每一层的输出梯度作为下一层的输入，直到传递到第一层为止。