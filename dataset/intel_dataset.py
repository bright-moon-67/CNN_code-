import os
import numpy as np
from PIL import Image
from backend import to_device, xp

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

'''找文件夹的两种方式：
1. 直接在 split_dir 下找子文件夹 cls_name
2. 先在 split_dir 下找子文件夹 split，再在 split 下找子文件夹 cls_name（某些数据集可能是这种嵌套结构）
'''
def _resolve_split_dir(root, split):
    nested = os.path.join(root, split, split)
    return nested if os.path.isdir(nested) else os.path.join(root, split)


class IntelImageDataset:
    """加载 Intel Image Classification 数据集并常驻内存 (uint8)，消除训练期磁盘 I/O 瓶颈。"""

    def __init__(self, root, split="seg_train", img_size=64):
        split_dir = _resolve_split_dir(root, split)  
        imgs, labels = [], [] #图片及其对应的标签
 
        for label_idx, cls_name in enumerate(CLASSES): #遍历所有的类别
            cls_dir = os.path.join(split_dir, cls_name) #拼接文件夹
            for fname in os.listdir(cls_dir): #逐个遍历
                if fname.lower().endswith((".jpg", ".jpeg", ".png")): #判断是否是图片
                    img = Image.open(os.path.join(cls_dir, fname)).convert("RGB") #转换为RGB模式
                    img = img.resize((img_size, img_size), Image.BILINEAR) #使用双线性插值法调整图片大小  
                    imgs.append(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)) #将图片转换为numpy数组，并将通道维度放到最前面[c, h, w]
                    labels.append(label_idx)

        self.images = np.stack(imgs, axis=0)  # (N, 3, H, W) uint8  把所有图片堆叠 (14034, 3, 64, 64)
        self.labels = np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)
    
    def iter_batches(self, batch_size=64, shuffle=True, augment=False, *,
                     color_jitter=0.0, drop_last=False):
        """按批次返回图片和标签。color_jitter 为亮度和对比度变化幅度。"""
        if not 0 <= color_jitter <= 1:
            raise ValueError("color_jitter must be between 0 and 1")

        size, _, height, width = self.images.shape
        pad = height // 8
        indices = np.random.permutation(size) if shuffle else np.arange(size)
        if drop_last:
            indices = indices[:size - size % batch_size]

        for start in range(0, len(indices), batch_size):
            idx = indices[start : start + batch_size]
            images = self.images[idx]
            if augment:
                flip = np.random.rand(len(images)) < 0.5
                images[flip] = images[flip, :, :, ::-1]
                if pad:
                    padded = np.pad(images, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
                    offsets = np.random.randint(0, 2 * pad + 1, size=(len(images), 2))
                    for index, (dy, dx) in enumerate(offsets):
                        images[index] = padded[index, :, dy : dy + height, dx : dx + width]

            x = images.astype(np.float32) / 255.0
            if augment and color_jitter:
                factor_shape = (len(x), 1, 1, 1)
                brightness = np.random.uniform(1 - color_jitter, 1 + color_jitter, factor_shape).astype(x.dtype)
                contrast = np.random.uniform(1 - color_jitter, 1 + color_jitter, factor_shape).astype(x.dtype)
                image_mean = x.mean(axis=(1, 2, 3), keepdims=True)
                x -= image_mean
                x *= contrast
                x += image_mean
                x *= brightness
                np.clip(x, 0.0, 1.0, out=x)

            x = (x - MEAN) / STD
            yield to_device(x, xp.float32), to_device(self.labels[idx], xp.int64)
