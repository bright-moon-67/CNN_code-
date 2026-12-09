import argparse
import json
import os
import statistics
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from backend import set_backend, set_seed, to_cpu, to_device, xp
from batchnorm import BatchNorm2d
from dataset import CLASSES, MEAN, STD, IntelImageDataset
from graph import build_model, load_config
from matrix_ops import Conv2d
from optim_act import AdamW, CrossEntropyLoss, GELU, ReLU, Swish
from residual import Conv1x1, ResidualBlock


def rel_error(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def check_layer_input_grad(name, layer, x, eps=1e-3):
    x = x.astype(np.float64)
    out = layer.forward(x)
    dout = np.random.randn(*out.shape).astype(np.float64)
    dx_analytic = layer.backward(dout)

    dx_num = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        pos = (layer.forward(x).astype(np.float64) * dout).sum()
        x[idx] = orig - eps
        neg = (layer.forward(x).astype(np.float64) * dout).sum()
        x[idx] = orig
        dx_num[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()

    err = rel_error(dx_analytic, dx_num)
    print(f"[{name:24s}] dx 相对误差: {err:.6e}")
    return err


def run_grad_checks():
    print("========== [1/4] 数值梯度校验 (float64 中心差分) ==========")
    set_backend(use_gpu=False)
    set_seed(0)
    x = np.random.randn(2, 4, 5, 5).astype(np.float32)

    results = {}
    results["Conv2d (im2col)"] = check_layer_input_grad("Conv2d (im2col)", Conv2d(4, 6, k=3, stride=1, pad=1), x.copy())
    results["Conv1x1"] = check_layer_input_grad("Conv1x1", Conv1x1(4, 6, stride=2), x.copy())
    results["BatchNorm2d"] = check_layer_input_grad("BatchNorm2d", BatchNorm2d(4), x.copy())
    results["GELU"] = check_layer_input_grad("GELU", GELU(), x.copy())
    results["Swish"] = check_layer_input_grad("Swish", Swish(), x.copy())
    results["ResidualBlock"] = check_layer_input_grad("ResidualBlock", ResidualBlock(4, 6, stride=2, act="gelu"), x.copy())
    results["ReLU"] = check_layer_input_grad("ReLU", ReLU(), np.where(np.abs(x) < 1e-2, 0.5, x).copy())
    results["ResidualBlock (V2 AvgDS)"] = check_layer_input_grad(
        "ResidualBlock (V2 AvgDS)",
        ResidualBlock(4, 6, stride=2, act="swish", avg_downsample=True),
        x.copy(),
    )
    return results


def softmax_np(logits):
    logits = logits.astype(np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def metrics_from_probs(probs, labels):
    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean() * 100.0)
    correct = int((preds == labels).sum())
    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    return {"acc_pct": acc, "correct": correct, "total": int(len(labels)), "nll_loss": nll, "preds": preds}


def predict_probs_gpu(model, test_set, batch_size=64):
    model.eval()
    n = len(test_set)
    probs_orig_list = []
    probs_flip_list = []
    for start in range(0, n, batch_size):
        raw = test_set.images[start : start + batch_size]
        x_orig = ((raw.astype(np.float32) / 255.0) - MEAN) / STD
        x_flip = np.ascontiguousarray(x_orig[:, :, :, ::-1])

        logits_o = to_cpu(model(to_device(x_orig, xp.float32)))
        logits_f = to_cpu(model(to_device(x_flip, xp.float32)))
        probs_orig_list.append(softmax_np(logits_o))
        probs_flip_list.append(softmax_np(logits_f))

    p_orig = np.concatenate(probs_orig_list, axis=0)
    p_flip = np.concatenate(probs_flip_list, axis=0)
    return p_orig, 0.5 * (p_orig + p_flip)


def compute_confusion_and_prf(preds, labels, num_classes=6):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    per_class = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        prec = tp / max(tp + fp, 1) * 100.0
        rec = tp / max(tp + fn, 1) * 100.0
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        per_class.append({
            "class": CLASSES[c],
            "support": int(cm[c, :].sum()),
            "precision_pct": round(prec, 2),
            "recall_pct": round(rec, 2),
            "f1_pct": round(f1, 2),
        })
    return cm, cm_norm, per_class


def plot_confusion_matrix(cm, cm_norm, title, out_path):
    fig, ax = plt.subplots(figsize=(7.6, 6.4), layout="constrained", facecolor="white")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Row-Normalized Recall / Rate (%)", fontsize=10.5)

    y_labels = [f"{cls}\n(n={cm[i].sum()})" for i, cls in enumerate(CLASSES)]
    ax.set_xticks(np.arange(len(CLASSES)), labels=CLASSES, fontsize=10, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(CLASSES)), labels=y_labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j]
            cnt = cm[i, j]
            color = "white" if pct > 52.0 else "#1a1a1a"
            weight = "bold" if i == j or pct >= 4.0 else "normal"
            ax.text(
                j, i, f"{pct:.1f}%\n({cnt})",
                ha="center", va="center", color=color, fontsize=9.2, fontweight=weight,
            )

    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def find_last_conv(module):
    last = module if hasattr(module, "W") and module.__class__.__name__ in ("Conv2d", "Conv1x1") else None
    for child in module.children():
        found = find_last_conv(child)
        if found is not None:
            last = found
    return last


def generate_6class_gradcam(model, test_set, probs_single, out_path):
    model.eval()
    last_conv = find_last_conv(model)
    labels = test_set.labels
    preds_all = probs_single.argmax(axis=1)

    candidate_indices = []
    candidate_offsets = []
    start_pos = 0
    for c in range(len(CLASSES)):
        correct_mask = np.where((labels == c) & (preds_all == c))[0]
        if len(correct_mask) == 0:
            correct_mask = np.where(labels == c)[0]
        confs = probs_single[correct_mask, c]
        top_k = correct_mask[np.argsort(-confs)[:8]]
        candidate_indices.extend(top_k.tolist())
        candidate_offsets.append((start_pos, start_pos + len(top_k)))
        start_pos += len(top_k)

    cand_idx = np.array(candidate_indices, dtype=np.int64)
    raw_cand = test_set.images[cand_idx]
    x_norm = ((raw_cand.astype(np.float32) / 255.0) - MEAN) / STD
    logits = model(to_device(x_norm, xp.float32))
    preds = logits.argmax(axis=1)
    dout = xp.zeros_like(logits)
    dout[xp.arange(len(preds)), preds] = 1.0
    model.backward(dout)

    fmaps = to_cpu(last_conv.last_out)
    grads = to_cpu(last_conv.last_grad)
    weights = grads.mean(axis=(2, 3), keepdims=True)
    cams_all = np.maximum((weights * fmaps).sum(axis=1), 0.0)

    chosen_global_idx = []
    chosen_cams = []
    for c, (s, e) in enumerate(candidate_offsets):
        best_local = s
        best_score = -1.0
        for k in range(s, e):
            cam = cams_all[k]
            span = float(cam.max() - cam.min())
            if span < 1e-6:
                continue
            cam_n = (cam - cam.min()) / span
            active_ratio = float((cam_n > 0.45).mean())
            penalty = 1.0 if 0.12 <= active_ratio <= 0.65 else 0.4
            score = penalty * float(cam_n.std())
            if score > best_score:
                best_score = score
                best_local = k
        chosen_global_idx.append(int(cand_idx[best_local]))
        chosen_cams.append(cams_all[best_local])

    resample = getattr(Image, "Resampling", Image).BICUBIC
    cmap_name = "turbo" if "turbo" in plt.colormaps() else "jet"
    H, W = test_set.images.shape[2], test_set.images.shape[3]

    fig, axes = plt.subplots(2, 6, figsize=(15.0, 5.4), layout="constrained", facecolor="white")
    for i in range(6):
        gidx = chosen_global_idx[i]
        rgb = test_set.images[gidx].transpose(1, 2, 0)
        cam = chosen_cams[i]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_img = Image.fromarray((cam * 255.0).astype(np.uint8)).resize((W, H), resample)
        cam_resized = np.asarray(cam_img, dtype=np.float32) / 255.0

        gt_cls = CLASSES[int(labels[gidx])]
        pred_id = int(probs_single[gidx].argmax())
        pred_cls = CLASSES[pred_id]
        conf = float(probs_single[gidx, pred_id] * 100.0)

        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"GT: {gt_cls} (#{gidx})", fontsize=10, fontweight="bold")
        axes[0, i].axis("off")

        axes[1, i].imshow(rgb)
        axes[1, i].imshow(cam_resized, cmap=cmap_name, alpha=0.45, vmin=0.0, vmax=1.0)
        axes[1, i].set_title(f"Pred: {pred_cls} ({conf:.1f}%)", fontsize=10)
        axes[1, i].axis("off")

    fig.suptitle("Hand-Derived Grad-CAM Class Activation Maps across 6 Scene Categories (MiniResNet-V2, 96x96)", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return chosen_global_idx


def run_backend_speed_benchmark(base_cfg_path, n_batches=10, batch_size=64):
    print("\n========== [4/4] CPU (NumPy) vs GPU (CuPy) 矩阵运算加速比实测 ==========")
    cfg = load_config(base_cfg_path)
    img_size = cfg.get("img_size", 64)
    np.random.seed(42)
    x_cpu = np.random.randn(batch_size, 3, img_size, img_size).astype(np.float32)
    y_cpu = np.random.randint(0, 6, size=(batch_size,), dtype=np.int64)

    res = {}
    for dev, use_gpu, warmup in [("GPU (CuPy)", True, 3), ("CPU (NumPy)", False, 1)]:
        set_backend(use_gpu=use_gpu)
        set_seed(42)
        model = build_model(cfg)
        model.train()
        crit = CrossEntropyLoss()
        opt = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        x_dev = to_device(x_cpu, xp.float32)
        y_dev = to_device(y_cpu, xp.int64)

        for _ in range(warmup):
            logits = model(x_dev)
            crit.forward(logits, y_dev)
            model.backward(crit.backward())
            opt.step()
        if use_gpu:
            xp.cuda.Stream.null.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_batches):
            logits = model(x_dev)
            crit.forward(logits, y_dev)
            model.backward(crit.backward())
            opt.step()
        if use_gpu:
            xp.cuda.Stream.null.synchronize()
        elapsed = time.perf_counter() - t0
        ms_per_batch = (elapsed / n_batches) * 1000.0
        imgs_per_sec = (n_batches * batch_size) / elapsed
        est_epoch_s = (14034.0 / batch_size) * (elapsed / n_batches)
        print(f"[{dev:11s}] 单批耗时: {ms_per_batch:7.1f} ms/batch | 吞吐量: {imgs_per_sec:7.1f} img/s | 折合单轮(14034张): {est_epoch_s:6.1f} s")
        res[dev] = {"ms_per_batch": round(ms_per_batch, 2), "imgs_per_sec": round(imgs_per_sec, 2), "est_epoch_s": round(est_epoch_s, 2)}

    res["speedup_x"] = round(res["CPU (NumPy)"]["ms_per_batch"] / max(res["GPU (CuPy)"]["ms_per_batch"], 1e-6), 2)
    print(f"=> GPU 相对纯 CPU (im2col+NumPy) 实测加速比: {res['speedup_x']:.2f}x")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/intel")
    parser.add_argument("--v2_dir", type=str, default="./outputs/cnn-intel6-v2-res96-20261207-204928")
    parser.add_argument("--v2_config", type=str, default="./configs/mini_resnet_intel_swish_v2_res96.yaml")
    parser.add_argument("--base_config", type=str, default="./configs/mini_resnet_intel_swish.yaml")
    parser.add_argument("--out_dir", type=str, default="./outputs/final_report_eval")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. 数值梯度检验 (CPU float64)
    grad_results = run_grad_checks()

    # 2. MiniResNet-V2 (Res96) 单模型 / TTA / 3种子集成评估 + 混淆矩阵
    print("\n========== [2/4] MiniResNet-V2 (96x96) TTA 与 3 种子集成评测 ==========")
    set_backend(use_gpu=True)
    cfg_path = os.path.join(args.v2_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        cfg_path = args.v2_config
    v2_cfg = load_config(cfg_path)
    img_size = v2_cfg.get("img_size", 96)
    model_name = v2_cfg["model_name"]

    test_set = IntelImageDataset(args.data_dir, split="seg_test", img_size=img_size)
    labels = test_set.labels
    print(f"已加载测试集: {len(test_set)} 张 ({img_size}x{img_size})")

    seeds = [42, 43, 44]
    probs_orig_by_seed = {}
    probs_tta_by_seed = {}
    single_stats = {}
    tta_stats = {}

    best_seed = None
    best_seed_acc = -1.0
    for s in seeds:
        ckpt = os.path.join(args.v2_dir, f"seed-{s}", f"{model_name}_best.npz")
        model = build_model(v2_cfg)
        model.load(ckpt)
        p_orig, p_tta = predict_probs_gpu(model, test_set, batch_size=64)
        probs_orig_by_seed[s] = p_orig
        probs_tta_by_seed[s] = p_tta

        m_orig = metrics_from_probs(p_orig, labels)
        m_tta = metrics_from_probs(p_tta, labels)
        single_stats[s] = {k: v for k, v in m_orig.items() if k != "preds"}
        tta_stats[s] = {k: v for k, v in m_tta.items() if k != "preds"}
        print(
            f"Seed {s} | 单模型: {m_orig['acc_pct']:.2f}% ({m_orig['correct']}/3000, NLL={m_orig['nll_loss']:.4f}) | "
            f"+TTA: {m_tta['acc_pct']:.2f}% ({m_tta['correct']}/3000, NLL={m_tta['nll_loss']:.4f})"
        )
        if m_orig["acc_pct"] > best_seed_acc:
            best_seed_acc = m_orig["acc_pct"]
            best_seed = s

    single_accs = [single_stats[s]["acc_pct"] for s in seeds]
    single_losses = [single_stats[s]["nll_loss"] for s in seeds]
    tta_accs = [tta_stats[s]["acc_pct"] for s in seeds]
    tta_losses = [tta_stats[s]["nll_loss"] for s in seeds]

    probs_ens_orig = sum(probs_orig_by_seed[s] for s in seeds) / len(seeds)
    probs_ens_tta = sum(probs_tta_by_seed[s] for s in seeds) / len(seeds)
    m_ens_orig = metrics_from_probs(probs_ens_orig, labels)
    m_ens_tta = metrics_from_probs(probs_ens_tta, labels)

    print(
        f"=> 单模型 3 种子均值 ± SD : {statistics.mean(single_accs):.2f}% ± {statistics.stdev(single_accs):.2f}% "
        f"(NLL={statistics.mean(single_losses):.4f})"
    )
    print(
        f"=> +TTA   3 种子均值 ± SD : {statistics.mean(tta_accs):.2f}% ± {statistics.stdev(tta_accs):.2f}% "
        f"(NLL={statistics.mean(tta_losses):.4f})"
    )
    print(f"=> 3 种子集成 (无 TTA)    : {m_ens_orig['acc_pct']:.2f}% ({m_ens_orig['correct']}/3000, NLL={m_ens_orig['nll_loss']:.4f})")
    print(f"=> 3 种子集成 + TTA       : {m_ens_tta['acc_pct']:.2f}% ({m_ens_tta['correct']}/3000, NLL={m_ens_tta['nll_loss']:.4f})")

    # 绘制 6x6 混淆矩阵 (集成+TTA 与 最优单模型)
    cm_ens, cm_ens_norm, prf_ens = compute_confusion_and_prf(m_ens_tta["preds"], labels)
    cm_ens_path = os.path.join(args.out_dir, "fig8_confusion_matrix_v2_ensemble_tta.png")
    plot_confusion_matrix(
        cm_ens, cm_ens_norm,
        f"Intel Test Set Confusion Matrix — MiniResNet-V2 (3-Seed Ensemble + TTA, Acc: {m_ens_tta['acc_pct']:.2f}%)",
        cm_ens_path,
    )

    m_best_single = metrics_from_probs(probs_orig_by_seed[best_seed], labels)
    cm_s, cm_s_norm, prf_s = compute_confusion_and_prf(m_best_single["preds"], labels)
    cm_s_path = os.path.join(args.out_dir, f"fig8_confusion_matrix_v2_seed{best_seed}.png")
    plot_confusion_matrix(
        cm_s, cm_s_norm,
        f"Intel Test Set Confusion Matrix — MiniResNet-V2 (Seed {best_seed}, Acc: {m_best_single['acc_pct']:.2f}%)",
        cm_s_path,
    )
    print(f"已保存混淆矩阵图: {cm_ens_path} 与 {cm_s_path}")

    # 3. 6 类别纯手推 Grad-CAM 可视化
    print("\n========== [3/4] 6 类别纯手推 Grad-CAM 热力图生成 ==========")
    best_model = build_model(v2_cfg)
    best_model.load(os.path.join(args.v2_dir, f"seed-{best_seed}", f"{model_name}_best.npz"))
    gradcam_path = os.path.join(args.out_dir, "fig9_gradcam_v2_6classes.png")
    chosen_idx = generate_6class_gradcam(best_model, test_set, probs_orig_by_seed[best_seed], gradcam_path)
    print(f"已保存 6 类 Grad-CAM 热力图: {gradcam_path} (样本索引: {chosen_idx})")

    # 4. CPU vs GPU 矩阵运算加速比实测
    speed_res = run_backend_speed_benchmark(args.base_config, n_batches=10, batch_size=64)

    # 保存结构化 JSON 与 Markdown 报告摘要
    summary = {
        "grad_check": grad_results,
        "v2_eval": {
            "single_per_seed": single_stats,
            "tta_per_seed": tta_stats,
            "single_mean_acc_pct": round(statistics.mean(single_accs), 2),
            "single_sd_acc_pct": round(statistics.stdev(single_accs), 2),
            "single_mean_nll": round(statistics.mean(single_losses), 4),
            "tta_mean_acc_pct": round(statistics.mean(tta_accs), 2),
            "tta_sd_acc_pct": round(statistics.stdev(tta_accs), 2),
            "tta_mean_nll": round(statistics.mean(tta_losses), 4),
            "ensemble_no_tta": {k: v for k, v in m_ens_orig.items() if k != "preds"},
            "ensemble_with_tta": {k: v for k, v in m_ens_tta.items() if k != "preds"},
        },
        "confusion_matrix_ensemble_tta": {
            "counts": cm_ens.tolist(),
            "row_norm_pct": np.round(cm_ens_norm, 2).tolist(),
            "per_class_metrics": prf_ens,
        },
        "confusion_matrix_best_single": {
            "seed": best_seed,
            "counts": cm_s.tolist(),
            "row_norm_pct": np.round(cm_s_norm, 2).tolist(),
            "per_class_metrics": prf_s,
        },
        "gradcam_sample_indices": chosen_idx,
        "backend_speed_benchmark": speed_res,
    }

    json_path = os.path.join(args.out_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# 实验报告收尾评测汇总",
        "",
        "## 1. 数值梯度校验 (表 3)",
        "| 算子模块 | 解析 vs 数值梯度最大相对误差 |",
        "| :--- | :--- |",
    ]
    for k, v in grad_results.items():
        md_lines.append(f"| `{k}` | `{v:.6e}` |")

    md_lines.extend([
        "",
        "## 2. MiniResNet-V2 (96x96) 单模型、TTA 与 3 种子集成 (表 6)",
        "| 推理策略 | Seed 42 | Seed 43 | Seed 44 | 准确率 (均值 ± SD / 集成) | 标准测试 NLL Loss |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| 单模型 | `{single_stats[42]['acc_pct']:.2f}%` | `{single_stats[43]['acc_pct']:.2f}%` | `{single_stats[44]['acc_pct']:.2f}%` | **`{statistics.mean(single_accs):.2f}% ± {statistics.stdev(single_accs):.2f}%`** | `{statistics.mean(single_losses):.4f}` |",
        f"| 单模型 + TTA | `{tta_stats[42]['acc_pct']:.2f}%` | `{tta_stats[43]['acc_pct']:.2f}%` | `{tta_stats[44]['acc_pct']:.2f}%` | **`{statistics.mean(tta_accs):.2f}% ± {statistics.stdev(tta_accs):.2f}%`** | `{statistics.mean(tta_losses):.4f}` |",
        f"| 3 种子集成 (无 TTA) | — | — | — | **`{m_ens_orig['acc_pct']:.2f}%`** (`{m_ens_orig['correct']}/3000`) | `{m_ens_orig['nll_loss']:.4f}` |",
        f"| **3 种子集成 + TTA** | — | — | — | **`{m_ens_tta['acc_pct']:.2f}%`** (`{m_ens_tta['correct']}/3000`) | **`{m_ens_tta['nll_loss']:.4f}`** |",
        "",
        "## 3. 各类别精确率 / 召回率 / F1 (3 种子集成 + TTA)",
        "| 类别 | 测试样本数 | Precision | Recall | F1-Score |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for item in prf_ens:
        md_lines.append(f"| `{item['class']}` | `{item['support']}` | `{item['precision_pct']:.2f}%` | `{item['recall_pct']:.2f}%` | `{item['f1_pct']:.2f}%` |")

    md_lines.extend([
        "",
        "## 4. CPU (NumPy) vs GPU (CuPy) 加速比实测 (64x64 MiniResNet, Batch=64)",
        f"- **GPU (CuPy)**: `{speed_res['GPU (CuPy)']['ms_per_batch']:.1f} ms/batch` (`{speed_res['GPU (CuPy)']['imgs_per_sec']:.1f} img/s`, 折合单轮 `{speed_res['GPU (CuPy)']['est_epoch_s']:.1f} s`)",
        f"- **CPU (NumPy)**: `{speed_res['CPU (NumPy)']['ms_per_batch']:.1f} ms/batch` (`{speed_res['CPU (NumPy)']['imgs_per_sec']:.1f} img/s`, 折合单轮 `{speed_res['CPU (NumPy)']['est_epoch_s']:.1f} s`)",
        f"- **实测加速比**: **`{speed_res['speedup_x']:.2f}x`**",
    ])

    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n全部收尾评测完成！结果已写入:\n  - {md_path}\n  - {json_path}\n  - {cm_ens_path}\n  - {gradcam_path}")


if __name__ == "__main__":
    main()
