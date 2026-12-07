from backend import xp

#im2col 和 col2im 分别指的是 "image to column" 和 "column to image" 的操作。它们是卷积神经网络中常用的技巧，用于将卷积操作转化为矩阵乘法，从而提高计算效率。
#im2col 输入 (C, H, W)  →  矩阵 (C·kh·kw, 输出像素数)
# 卷积的原始写法是"低效的嵌套循环",而矩阵乘法是几十年被压榨到极致的高性能库。转成矩阵后,同样的 FLOPs 能跑满硬件。

def im2col(x, kh, kw, stride=1, pad=0):
    """将 (N, C, H, W) 图像滑窗展开为二维矩阵 (N*out_h*out_w, C*kh*kw)。"""  #每一行代表一个感受野
    N, C, H, W = x.shape
    out_h = (H + 2 * pad - kh) // stride + 1   # out_h和out_w代表窗口所在的所有可能位置的数量，即输出特征图的高度和宽度。计算公式为：
    out_w = (W + 2 * pad - kw) // stride + 1   #原始+2*padding-卷积核大小 = 可移动的范围 再加上初始的时候1

    img = xp.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else x  #如果 pad>0 就在图像的高和宽上各加上 pad 个像素的零填充，否则不进行填充。pad=0时，img就是原始输入x。
    cols = xp.empty((N, C, kh, kw, out_h, out_w), dtype=x.dtype) # 创建一个空的数组 cols，用于存储滑动窗口展开后的结果。其形状为 (N, C, kh, kw, out_h, out_w)，其中 N 是批量大小，C 是通道数，kh 和 kw 是卷积核的高度和宽度，out_h 和 out_w 是输出特征图的高度和宽度。

    # 这里的pad和empty都是xp的函数，xp是一个代理类，可以根据当前的计算后端（NumPy 或 CuPy）动态调用相应的函数。这样，无论是在 CPU 上使用 NumPy 还是在 GPU 上使用 CuPy，代码都可以无缝运行。
    # img的大小就是 (N, C, H + 2 * pad, W + 2 * pad)，即在原始图像的高和宽上各加上 pad 个像素的零填充。
    for y in range(kh):  #遍历卷积核的每一行
        y_max = y + stride * out_h #计算后续纵向切片的结束位置（不包含该位置）
        for x_idx in range(kw):
            x_max = x_idx + stride * out_w   #使用y_max和x_max来切片img，从而刚好得到out_h 个位置
            cols[:, :, y, x_idx, :, :] = img[:, :, y:y_max:stride, x_idx:x_max:stride]   
            # 一次便可计算一批(N, C, out_h, out_w)
            
            # 表示固定卷积核内部的位置 (y, x_idx)，保存所有图像、所有通道、所有滑动窗口在这个相对位置上的数据。
            #只需要执行 kh * kw 次 Python 循环，就能提取所有滑动窗口的数据，而不必在 Python 层逐个遍历图像、通道和窗口。
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)  # (N, C, kh, kw, out_h, out_w) 转为 (N*out_h*out_w, C*kh*kw)

    #普通的 im2col 思路是一个窗口一个窗口地提取，每次取出一个窗口中的所有元素。而你这段代码恰好反过来，每次取出所有图片、所有通道、所有窗口中的同一个相对位置的元素，分别存好，最后再通过 transpose 和 reshape 将它们重新组合成完整的窗口。

def col2im(cols, x_shape, kh, kw, stride=1, pad=0): #还原梯度时，只需要知道原始图像的形状，不需要知道原始图像的具体像素值
    """im2col 的逆过程：将列梯度累加还原回 (N, C, H, W) 特征图梯度。"""
    N, C, H, W = x_shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1

    cols = cols.reshape(N, out_h, out_w, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)   #(N, out_h, out_w, C, kh, kw)
    img = xp.zeros((N, C, H + 2 * pad + stride - 1, W + 2 * pad + stride - 1), dtype=cols.dtype)

    for y in range(kh):
        y_max = y + stride * out_h
        for x_idx in range(kw):
            x_max = x_idx + stride * out_w
            img[:, :, y:y_max:stride, x_idx:x_max:stride] += cols[:, :, y, x_idx, :, :] #使用+= 而不是 = 是因为在卷积操作中，多个滑动窗口可能会覆盖同一个像素位置，因此在还原梯度时，需要将这些覆盖的梯度累加起来，而不是简单地覆盖原有的值。
            # 链式法则：当一个变量参与了多个计算分支时，它的梯度等于各个分支传回梯度的总和
    return img[:, :, pad:H + pad, pad:W + pad] #截取 去掉之前的填充区域和额外的缓冲空间


    # 实际运行时 将卷积核展开为矩阵，输入图像也展开为矩阵，然后进行矩阵乘法，最后再使用reshape将结果还原为图像的形式。