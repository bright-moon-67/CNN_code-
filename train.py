import argparse
import os
import time
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from backend import set_backend, set_seed, to_cpu, to_device, xp
from dataset import CLASSES, MEAN, STD, IntelImageDataset
from graph import build_model, load_config
from optim_act import SGD, AdamW, CosineAnnealingLR, CrossEntropyLoss


def find_last_conv(module):
    '''递归查找模型中最后一个卷积层（Conv2d 或 Conv1x1），用于 Grad-CAM 可视化。'''
    last = module if hasattr(module, "W") and module.__class__.__name__ in ("Conv2d", "Conv1x1") else None
    for child in module.children():
        found = find_last_conv(child)
        if found is not None:
            last = found
    return last


def evaluate(model, dataset, criterion, batch_size):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in dataset.iter_batches(batch_size=batch_size, shuffle=False, augment=False):
        logits = model(x)
        total_loss += criterion.forward(logits, y) * len(y)  #criterion = CrossEntropyLoss()
        correct += int((logits.argmax(axis=1) == y).sum())
        total += len(y)
    return total_loss / total, correct / total


def save_gradcam(model, dataset, out_path):
    """纯手搓 Grad-CAM 热力图：提取末层卷积特征图与反向传播梯度加权叠加。"""
    model.eval()
    last_conv = find_last_conv(model)
    idx = np.linspace(0, len(dataset) - 1, 6, dtype=int)

    raw_imgs = dataset.images[idx]  # (6, 3, H, W) uint8
    x_norm = ((raw_imgs.astype(np.float32) / 255.0) - MEAN) / STD
    x_dev = to_device(x_norm, xp.float32)

    logits = model(x_dev)
    preds = logits.argmax(axis=1)
    dout = xp.zeros_like(logits)
    dout[xp.arange(len(preds)), preds] = 1.0
    model.backward(dout)

    fmaps = to_cpu(last_conv.last_out)
    grads = to_cpu(last_conv.last_grad)
    weights = grads.mean(axis=(2, 3), keepdims=True)
    cams = np.maximum((weights * fmaps).sum(axis=1), 0.0)

    H, W = raw_imgs.shape[2], raw_imgs.shape[3]
    fig, axes = plt.subplots(2, 6, figsize=(15, 5))
    for i in range(6):
        rgb = raw_imgs[i].transpose(1, 2, 0)
        cam = cams[i]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.0

        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"GT: {CLASSES[dataset.labels[idx[i]]]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(rgb)
        axes[1, i].imshow(cam_resized, cmap="jet", alpha=0.45)
        axes[1, i].set_title(f"Pred: {CLASSES[int(to_cpu(preds[i]))]}")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/intel")
    parser.add_argument("--config", type=str, default="./configs/mini_resnet_intel.yaml")
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--out_dir", type=str, default="./outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_backend(use_gpu=(args.device == "gpu"))
    set_seed(args.seed)

    cfg = load_config(args.config)
    img_size = cfg.get("img_size", 64)
    batch_size = cfg.get("batch_size", 64)
    epochs = cfg.get("epochs", 30)
    color_jitter = cfg.get("color_jitter", 0.0)
    drop_last = cfg.get("drop_last", False)

    print(f"[1/3] 加载 Intel Image Classification ({img_size}x{img_size})...")
    train_set = IntelImageDataset(args.data_dir, split="seg_train", img_size=img_size)
    test_set = IntelImageDataset(args.data_dir, split="seg_test", img_size=img_size)
    print(f"训练集: {len(train_set)} 张 | 测试集: {len(test_set)} 张")
    if drop_last and len(train_set) < batch_size:
        raise ValueError("drop_last requires at least one full training batch")

    print(f"[2/3] 构建声明式网络: {cfg['model_name']} | 后端: {args.device.upper()}")
    model = build_model(cfg)
    params = model.parameters()
    total_params = sum(p.data.size for p in params)
    print(f"可训练参数总量: {total_params:,}")

    train_criterion = CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    test_criterion = CrossEntropyLoss()
    opt_name = cfg.get("optimizer", "adamw").lower()
    lr, wd = cfg.get("lr", 1e-3), cfg.get("weight_decay", 1e-2)
    optimizer = AdamW(params, lr=lr, weight_decay=wd) if opt_name == "adamw" else SGD(params, lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(
        optimizer, max_epochs=epochs, warmup_epochs=cfg.get("warmup_epochs", 0)
    )

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0

    print("[3/3] 开始训练...")
    for epoch in range(epochs):
        t0 = time.time()
        cur_lr = scheduler.step(epoch)
        model.train()

        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_set.iter_batches(
            batch_size=batch_size, shuffle=True, augment=True,
            color_jitter=color_jitter, drop_last=drop_last,
        ):
            logits = model(x)
            loss = train_criterion.forward(logits, y)
            model.backward(train_criterion.backward())
            optimizer.step()

            tr_loss += loss * len(y)
            tr_correct += int((logits.argmax(axis=1) == y).sum())
            tr_total += len(y)

        tr_loss /= tr_total
        tr_acc = tr_correct / tr_total
        te_loss, te_acc = evaluate(model, test_set, test_criterion, batch_size)

        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)

        if te_acc > best_acc:
            best_acc = te_acc
            model.save(os.path.join(args.out_dir, f"{cfg['model_name']}_best.npz"))

        dt = time.time() - t0
        print(
            f"Epoch [{epoch+1:02d}/{epochs:02d}] ({dt:.1f}s) lr={cur_lr:.5f} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | "
            f"Test Loss: {te_loss:.4f} Acc: {te_acc*100:.2f}% (Best: {best_acc*100:.2f}%)"
        )

    # 绘制训练曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["train_loss"], label="Train Loss")
    ax1.plot(history["test_loss"], label="Test Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()

    ax2.plot(history["train_acc"], label="Train Acc")
    ax2.plot(history["test_acc"], label="Test Acc")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"{cfg['model_name']}_curves.png"), dpi=150)
    plt.close()

    # 加载最优权重生成 Grad-CAM 可解释性热力图
    model.load(os.path.join(args.out_dir, f"{cfg['model_name']}_best.npz"))
    # save_gradcam(model, test_set, os.path.join(args.out_dir, f"{cfg['model_name']}_gradcam.png"))
    print(f"训练完成！最优测试集准确率: {best_acc*100:.2f}%，结果已保存至 {args.out_dir}")


if __name__ == "__main__":
    main()
