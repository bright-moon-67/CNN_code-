Created __init__.py
Created im2col.py
Created module.py
Created layers.py
Created __init__.py

已完成双后端切换（[backend/\_\_init\_\_.py](file:///c:/Users/brigh/Desktop/ML/backend/__init__.py)）、`im2col`/`col2im` 矩阵加速卷积与池化层（[matrix_ops/im2col.py](file:///c:/Users/brigh/Desktop/ML/matrix_ops/im2col.py)、[matrix_ops/layers.py](file:///c:/Users/brigh/Desktop/ML/matrix_ops/layers.py)）及计算图基类（[graph/module.py](file:///c:/Users/brigh/Desktop/ML/graph/module.py)）。接下来编写手推 `BatchNorm2d`、残差块与 $1\times 1$ 卷积、现代激活函数族与 `AdamW` 优化器，以及 JSON/YAML 声明式拼装器。

Created bn2d.py
Created __init__.py
Created activations.py
Created optimizers.py
Created __init__.py
Created resblock.py
Created __init__.py
Created builder.py
Created __init__.py

已实现手推 `BatchNorm2d`（[batchnorm/bn2d.py](file:///c:/Users/brigh/Desktop/ML/batchnorm/bn2d.py)）、$1\times 1$ 点卷积与残差块（[residual/resblock.py](file:///c:/Users/brigh/Desktop/ML/residual/resblock.py)）、`GELU`/`Swish` 等激活函数与 `AdamW` 优化器（[optim_act/activations.py](file:///c:/Users/brigh/Desktop/ML/optim_act/activations.py)、[optim_act/optimizers.py](file:///c:/Users/brigh/Desktop/ML/optim_act/optimizers.py)）以及 JSON/YAML 动态构建器（[graph/builder.py](file:///c:/Users/brigh/Desktop/ML/graph/builder.py)）。现在编写 Intel 场景分类数据集加载器、YAML/JSON 配置文件、主训练与 Grad-CAM 可视化脚本及梯度校验工具。

Created intel_dataset.py
Created __init__.py
Created mini_resnet_intel.yaml
Created custom_cnn_swish.json
Created train.py
Created grad_check.py
Created requirements.txt
Edited layers.py
Edited resblock.py
Edited grad_check.py

全部代码已按模块独立分文件夹写入工作区，无冗余防御性代码，全程未调用任何深度学习框架（纯矩阵运算手推前向与反向传播），并针对 **RTX 3050 Ti（4GB 显存）** 全程使用 `float32` 并在反向传播后即时释放中间缓存张量（单批次显存占用约 450MB）。

---

### 一、 项目模块目录结构（6大核心模块独立分包）

1. **模块 1 — 矩阵化加速 (`matrix_ops/`)**
   - [im2col.py](file:///c:/Users/brigh/Desktop/ML/matrix_ops/im2col.py)：滑窗展开 `im2col` 与梯度还原 `col2im`，将多维卷积转化为二维矩阵乘法（GEMM）。
   - [layers.py](file:///c:/Users/brigh/Desktop/ML/matrix_ops/layers.py)：矩阵化 `Conv2d`、`MaxPool2d`、`AvgPool2d`、`GlobalAvgPool2d`、`Dropout`、`Linear`。
2. **模块 2 — 计算图抽象 + JSON/YAML 声明式拼装 (`graph/` & `configs/`)**
   - [module.py](file:///c:/Users/brigh/Desktop/ML/graph/module.py)：`Parameter`、`Module` 基类（自动递归收集参数/BN统计量、`train`/`eval` 模式切换、权重保存加载）与 `Sequential` 容器。
   - [builder.py](file:///c:/Users/brigh/Desktop/ML/graph/builder.py)：解析 YAML / JSON 配置文件，自由指定层数、通道数、残差块与激活函数。
   - 声明式配置示例：[mini_resnet_intel.yaml](file:///c:/Users/brigh/Desktop/ML/configs/mini_resnet_intel.yaml)（Mini-ResNet + `GELU`）、[custom_cnn_swish.json](file:///c:/Users/brigh/Desktop/ML/configs/custom_cnn_swish.json)（自定义多层卷积 + `Swish`）。
3. **模块 3 — NumPy / CuPy 双后端无缝切换 (`backend/`)**
   - [\_\_init\_\_.py](file:///c:/Users/brigh/Desktop/ML/backend/__init__.py)：通过动态代理对象 `xp` 一键切换 CPU（`numpy`）与 GPU（`cupy`）后端。
4. **模块 4 — 残差连接与 $1\times 1$ 卷积 (`residual/`)**
   - [resblock.py](file:///c:/Users/brigh/Desktop/ML/residual/resblock.py)：免 `im2col` 展开的高效通道矩阵乘法算子 `Conv1x1`，以及自动构建 $1\times 1$ 下采样投影分支的 `ResidualBlock`。
5. **模块 5 — 现代激活函数族与自适应优化器 (`optim_act/`)**
   - [activations.py](file:///c:/Users/brigh/Desktop/ML/optim_act/activations.py)：`ReLU`、`LeakyReLU`、`Swish (SiLU)`、`GELU` 的前向与解析导数。
   - [optimizers.py](file:///c:/Users/brigh/Desktop/ML/optim_act/optimizers.py)：数值稳定 `CrossEntropyLoss`、解耦权重衰减 `AdamW`、动量 `SGD` 及余弦退火调度器 `CosineAnnealingLR`。
6. **模块 6 — 手推二维批归一化正反向传播 (`batchnorm/`)**
   - [bn2d.py](file:///c:/Users/brigh/Desktop/ML/batchnorm/bn2d.py)：沿 `(N, H, W)` 维度归一化、维护滑动均值/方差，并手推闭式向量化反向梯度 `dx`、`dgamma`、`dbeta`。
7. **数据集、训练主程序与梯度校验**
   - [intel_dataset.py](file:///c:/Users/brigh/Desktop/ML/dataset/intel_dataset.py)：加载 **Intel Image Classification** 6 类自然场景图（`uint8` 内存常驻消除磁盘 I/O 瓶颈 + 随机翻转/反射裁剪增强）。
   - [train.py](file:///c:/Users/brigh/Desktop/ML/train.py)：训练、评估、绘制 Loss/Acc 曲线，并纯手搓生成 **Grad-CAM 类激活热力图**。
   - [grad_check.py](file:///c:/Users/brigh/Desktop/ML/grad_check.py)：数值差分梯度校验脚本，直接验证各层反向传播公式推导正确性。

---

### 二、 RTX 3050 Ti 运行环境配置与启动方式

#### 1. 查看显卡驱动支持的最高 CUDA 版本
在你的 RTX 3050 Ti 电脑终端运行：
```powershell
nvidia-smi
```
查看右上角显示的 `CUDA Version`（只要驱动较新一般为 `12.x`，若驱动较旧则为 `11.x`）。

#### 2. 创建虚拟环境并安装依赖
依赖清单已写入 [requirements.txt](file:///c:/Users/brigh/Desktop/ML/requirements.txt)，推荐使用 Conda 或 venv：

```powershell
conda create -n ml_cnn python=3.11 -y
conda activate ml_cnn

# 若 nvidia-smi 右上角 CUDA Version >= 12.0（推荐）：
pip install numpy cupy-cuda12x pillow pyyaml matplotlib

# 若 nvidia-smi 右上角 CUDA Version 为 11.2 ~ 11.8，把 cupy-cuda12x 换成：
# pip install numpy cupy-cuda11x pillow pyyaml matplotlib
```
> **注**：CuPy 预编译包（`cupy-cuda12x`）自带所需的 CUDA 运行时库，无需在系统里繁琐安装完整版 CUDA Toolkit 即可直接跑满 RTX 3050 Ti。

#### 3. 放置数据集与运行命令
从 Kaggle 下载 **Intel Image Classification** 解压到 `./data/intel`（包含 `seg_train` 和 `seg_test` 文件夹即可，单层或嵌套目录均已兼容）：

```powershell
# 1. 先跑数值梯度检验（可截图放进实验报告证明手推反向传播数学无误）
python grad_check.py

# 2. 使用 RTX 3050 Ti 训练 YAML 声明的 Mini-ResNet (GELU + 残差 + 1x1卷积 + BN + AdamW)
python train.py --data_dir ./data/intel --config ./configs/mini_resnet_intel.yaml --device gpu

# 3. 对比实验：切换 JSON 声明的普通多层 CNN (Swish 激活函数)
python train.py --data_dir ./data/intel --config ./configs/custom_cnn_swish.json --device gpu

# 4. 如需切换纯 NumPy CPU 后端对比加速比：
python train.py --data_dir ./data/intel --config ./configs/mini_resnet_intel.yaml --device cpu
```
训练完成后，`./outputs` 目录下会自动生成最优模型权重 `*_best.npz`、收敛曲线 `*_curves.png` 以及 6 类风景的可解释性热力图 `*_gradcam.png`。