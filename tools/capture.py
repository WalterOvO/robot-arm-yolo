"""
YOLO 训练数据采集 —— 对目标物体拍照, 按类别分目录存储

启动:  python yolo_capture.py
       python yolo_capture.py --class cup     # 指定类别名
       python yolo_capture.py --num 100       # 采集100张
       python yolo_capture.py --interval 0.5  # 自动模式, 每0.5秒拍一张

目录结构:
  dataset/
    images/
      cup_0001.jpg
      cup_0002.jpg
      ...

按 S 保存当前帧 | 按 C 切换类别 | 按 A 切换自动模式 | ESC 退出
"""

import cv2
import os
import argparse
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ============================================================
# 配置
# ============================================================
DATASET_DIR = "./dataset/images"
CAMERA_ID = 0

os.makedirs(DATASET_DIR, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="YOLO 训练数据采集")
    parser.add_argument("--class", dest="cls", type=str, default="object",
                        help="类别名称 (默认 object)")
    parser.add_argument("--num", type=int, default=0,
                        help="采集张数上限, 0=不限")
    parser.add_argument("--interval", type=float, default=0,
                        help="自动采集间隔 (秒), 0=手动")
    parser.add_argument("--camera", type=int, default=CAMERA_ID)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 (id={args.camera})")

    class_names = [args.cls]
    current_class = 0
    count = 0
    auto = args.interval > 0
    last_auto_time = 0

    print("=" * 60)
    print("YOLO 训练数据采集")
    print(f"  类别: {args.cls}")
    print(f"  保存目录: {DATASET_DIR}/")
    print(f"  模式: {'自动 (间隔%.1fs)' % args.interval if auto else '手动'}")
    print("-" * 60)
    print("  S = 保存当前帧    C = 切换类别")
    print("  A = 切换自动/手动  ESC = 退出")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 自动模式
        if auto and time.time() - last_auto_time > args.interval:
            last_auto_time = time.time()
            fname = f"{class_names[current_class]}_{count:05d}.jpg"
            cv2.imwrite(os.path.join(DATASET_DIR, fname), frame)
            count += 1
            print(f"\r  已保存 {count} 张", end="")

        if args.num > 0 and count >= args.num:
            print(f"\n已达到目标数量 {args.num}")
            break

        # 预览
        display = frame.copy()
        info_lines = [
            f"Class: {class_names[current_class]}",
            f"Saved: {count}",
            f"Mode: {'AUTO' if auto else 'MANUAL'}",
        ]
        for i, text in enumerate(info_lines):
            cv2.putText(display, text, (10, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("YOLO Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break
        elif key == ord('s') or key == ord('S'):
            fname = f"{class_names[current_class]}_{count:05d}.jpg"
            cv2.imwrite(os.path.join(DATASET_DIR, fname), frame)
            count += 1
            print(f"  [+] {fname}  (共 {count} 张)")
        elif key == ord('c') or key == ord('C'):
            new_cls = input(f"\n  输入新类别名 (当前: {class_names[current_class]}): ").strip()
            if new_cls:
                if new_cls in class_names:
                    current_class = class_names.index(new_cls)
                    print(f"  切换到已有类别: {new_cls}")
                else:
                    class_names.append(new_cls)
                    current_class = len(class_names) - 1
                    print(f"  新增类别: {new_cls}")
            else:
                current_class = (current_class + 1) % len(class_names)
                print(f"  切换到: {class_names[current_class]}")
        elif key == ord('a') or key == ord('A'):
            auto = not auto
            print(f"  自动模式: {'开启' if auto else '关闭'}")
            last_auto_time = time.time()

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n采集结束, 共 {count} 张图片")
    print(f"图片位置: {DATASET_DIR}/")
    print(f"\n下一步: 运行 yolo_label.py 进行标注")


if __name__ == "__main__":
    main()
