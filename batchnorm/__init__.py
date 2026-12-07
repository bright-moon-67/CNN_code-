from batchnorm.bn2d import BatchNorm2d

# 当Python 执行 import batchnorm 时，会执行该包下的 __init__.py 文件

# 如果没有这行代码：需要 from batchnorm.bn2d import BatchNorm2d
# 有了这行代码：可以直接 from batchnorm import BatchNorm2d.
# 即使以后将 bn2d.py 重命名或者移动到其他目录，只需要修改 __init__.py，外部调用代码就不需要改变。

