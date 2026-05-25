"""
YOLOv8 自训练 —— 从标注数据训练自定义检测模型

前置步骤:
  1. python yolo_capture.py           # 采集图片
  2. python yolo_label.py             # 标注边界框
  3. python yolo_train.py             # 训练模型 (本脚本)

训练完成后:
  runs/detect/train/weights/best.pt   # 最优模型
  python yolo_detect.py --model runs/detect/train/weights/best.pt
"""

import os
import glob
import random
import shutil
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import yaml

TRAIN_RATIO = 0.85


# ============================================================
def prepare_dataset(dataset_dir):
# ============================================================
    """
    组织为 YOLOv8 标准目录结构:
      dataset/
        images/train/   images/val/
        labels/train/   labels/val/
        data.yaml
    """
    images_dir = os.path.join(dataset_dir, "images")

    # 找所有图片
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    all_imgs = []
    for ext in exts:
        all_imgs.extend(glob.glob(os.path.join(images_dir, ext)))
    all_imgs = sorted(all_imgs)

    if not all_imgs:
        raise FileNotFoundError(
            f"在 {images_dir}/ 下未找到图片\n"
            "请先运行 yolo_capture.py 采集图片, 再运行 yolo_label.py 标注"
        )

    # 区分已标注/未标注
    labeled, unlabeled = [], []
    for img in all_imgs:
        txt = os.path.splitext(img)[0] + ".txt"
        if os.path.exists(txt):
            labeled.append(img)
        else:
            unlabeled.append(img)

    print(f"图片总数: {len(all_imgs)}")
    print(f"  已标注: {len(labeled)}")
    print(f"  未标注: {len(unlabeled)}  (将跳过)")

    if len(labeled) < 10:
        raise RuntimeError(
            f"已标注图片仅 {len(labeled)} 张, 至少需要 10 张才能训练\n"
            "请用 yolo_label.py 标注更多图片"
        )

    # 把未标注的移走
    if unlabeled:
        unlabeled_dir = os.path.join(dataset_dir, "unlabeled")
        os.makedirs(unlabeled_dir, exist_ok=True)
        for img in unlabeled:
            shutil.move(img, os.path.join(unlabeled_dir, os.path.basename(img)))

    # 读取/推断类别
    cls_file = os.path.join(dataset_dir, "classes.txt")
    if os.path.exists(cls_file):
        with open(cls_file) as f:
            class_names = [l.strip() for l in f if l.strip()]
    else:
        ids = set()
        for img in labeled:
            txt = os.path.splitext(img)[0] + ".txt"
            with open(txt) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        ids.add(int(parts[0]))
        class_names = [f"class_{i}" for i in sorted(ids)]
        with open(cls_file, "w") as f:
            for c in class_names:
                f.write(c + "\n")

    print(f"类别 ({len(class_names)}): {class_names}")

    # 随机划分 train/val
    random.seed(42)
    random.shuffle(labeled)
    n_train = int(len(labeled) * TRAIN_RATIO)
    splits = {"train": labeled[:n_train], "val": labeled[n_train:]}

    # 构建目录结构
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            path = os.path.join(dataset_dir, kind, split)
            if os.path.exists(path):
                shutil.rmtree(path)
            os.makedirs(path, exist_ok=True)

    for split_name, img_list in splits.items():
        for img_path in img_list:
            name = os.path.basename(img_path)
            shutil.copy2(img_path,
                         os.path.join(dataset_dir, "images", split_name, name))
            txt_src = os.path.splitext(img_path)[0] + ".txt"
            txt_dst = os.path.join(dataset_dir, "labels", split_name,
                                   os.path.splitext(name)[0] + ".txt")
            if os.path.exists(txt_src):
                shutil.copy2(txt_src, txt_dst)

        print(f"  {split_name}: {len(img_list)} 张")

    # 生成 data.yaml
    data_yaml = {
        "path": os.path.abspath(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)

    print(f"\ndata.yaml → {yaml_path}")
    return yaml_path, len(class_names)


# ============================================================
def train_model(yaml_path, model_size="n", epochs=50, imgsz=640, device="cpu"):
# ============================================================
    from ultralytics import YOLO

    model_name = f"yolov8{model_size}.pt"
    print(f"\n{'='*60}")
    print(f"开始训练")
    print(f"  基础模型: {model_name}")
    print(f"  数据配置: {yaml_path}")
    print(f"  轮数: {epochs}  尺寸: {imgsz}  设备: {device}")
    print(f"{'='*60}\n")

    model = YOLO(model_name)
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        patience=15,
        batch=8 if device == "cpu" else 16,
        workers=0 if os.name == "nt" else 4,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0,
    )

    best_path = os.path.join(results.save_dir, "weights", "best.pt")
    print(f"\n{'='*60}")
    print(f"训练完成! 最优模型: {best_path}")
    print(f"{'='*60}")
    print(f"\n  测试: python yolo_detect.py --model {best_path}")
    return best_path


# ============================================================
def main():
# ============================================================
    parser = argparse.ArgumentParser(description="YOLOv8 自训练")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", type=str, default="n",
                        help="模型大小 n/s/m/l/x")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dataset", type=str, default="./dataset")
    args = parser.parse_args()

    print("=" * 60)
    print("Step 1/2: 准备数据集")
    print("=" * 60)
    yaml_path, nc = prepare_dataset(args.dataset)

    print(f"\n{'='*60}")
    print(f"Step 2/2: 训练 ({nc} 类)")
    print(f"{'='*60}")
    train_model(yaml_path, model_size=args.model, epochs=args.epochs,
                imgsz=args.imgsz, device=args.device)


if __name__ == "__main__":
    main()
