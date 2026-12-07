import numpy as _np

# 让同一套神经网络代码，既能在 CPU 上使用 NumPy 运行，也能在 GPU 上使用 CuPy 运行，不需要修改网络层中的计算代码
# 单下划线 _ 是一种命名约定，表示这个变量主要供模块内部使用，并不是 Python 强制的私有属性

_backend = _np #_backend 初始化为 NumPy  运行在cpu上


'''_XPProxy 类：动态代理计算后端'''
class _XPProxy:
    """动态代理当前计算后端（NumPy 或 CuPy），实现全工程无缝切换。"""
    # 通过重写 __getattr__ 方法，_XPProxy 类可以拦截对其属性的访问请求，并将这些请求转发给当前的计算后端 _backend。
    # 这样，无论 _backend 是指向 NumPy 还是 CuPy，_XPProxy 都能正确地将属性访问请求传递给相应的后端，从而实现无缝切换。
    # __getattr__()：正常查找失败时才调用。

    def __getattr__(self, name):
        return getattr(_backend, name)  #就是根据当前 _backend 的值，动态找到对应的函数或属性。 例如：_backend = _np/cupy  那么getattr(_backend, "zeros")相当于调用 _np.zeros 或 cupy.zeros


xp = _XPProxy() #创建一个 _XPProxy 实例 xp，作为统一的接口来访问当前计算后端的函数和属性。

'''切换CPU/GPU后端的函数'''
def set_backend(use_gpu=True):
    global _backend
    if use_gpu:     # _cp其实指的是Cupy：CUDA+NumPy
        import cupy as _cp 
        _backend = _cp
    else:
        _backend = _np #_np其实指的是Numpy 运行在cpu上
    return _backend


def set_seed(seed=42):
    _np.random.seed(seed)
    if _backend is not _np:
        _backend.random.seed(seed) #设置 CuPy 随机种子



def to_device(arr, dtype=None): #将数据转换到当前计算设备即_backend
    return _backend.asarray(arr, dtype=dtype)  


def to_cpu(arr): #将数据转换到 CPU arr 是一个数组，可能是 NumPy 数组或 CuPy 数组。to_cpu 函数的作用是将这个数组转换为 NumPy 数组，以便在 CPU 上进行处理。
    return arr.get() if hasattr(arr, "get") else _np.asarray(arr)
