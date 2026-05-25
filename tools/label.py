"""
YOLO 图像标注工具 —— 鼠标拖拽画框, 键盘分配类别

启动:  python yolo_label.py
       python yolo_label.py --dir ./dataset/images

操作:
  鼠标拖拽     = 画边界框
  松开鼠标后   = 按数字键 0-9 选择类别
  N/P         = 下一张/上一张
  D           = 删除当前框
  R           = 删除当前图片所有框
  S           = 保存标注
  ESC         = 退出 (自动保存)

输出格式: YOLO (class_id cx cy w h, 归一化到 [0,1])
"""

import cv2
import os
import sys
import glob
import argparse
import json

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ============================================================
# 全局状态
# ============================================================
STATE = {
    "images": [],           # 所有图片路径
    "idx": 0,               # 当前图片索引
    "frame": None,          # 当前显示的图像 (含绘制)
    "raw": None,            # 原始图像
    "h": 0, "w": 0,         # 图像尺寸
    "boxes": [],            # 当前图片的框 [(cls_id, cx, cy, w, h), ...] 归一化
    "drawing": False,       # 是否正在拖拽
    "pt1": (0, 0),          # 拖拽起点
    "pt2": (0, 0),          # 拖拽终点
    "classes": ["object"],  # 类别列表
    "modified": False,      # 是否有未保存改动
}

# 预定义调色板
COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 255, 0), (255, 128, 0), (128, 0, 255),
    (0, 128, 255),
]


def load_label(img_path):
    """读取已有标注 (YOLO txt 格式)"""
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    boxes = []
    if os.path.exists(txt_path):
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    boxes.append([float(x) for x in parts])
    return boxes


def save_label(img_path, boxes, classes):
    """保存标注"""
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    with open(txt_path, "w") as f:
        for b in boxes:
            cls_id = int(b[0])
            f.write(f"{cls_id} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

    # 同时更新 classes.txt
    cls_path = os.path.join(os.path.dirname(img_path), "..", "classes.txt")
    with open(cls_path, "w") as f:
        for c in classes:
            f.write(c + "\n")


def load_image(idx):
    """加载第 idx 张图片及其标注"""
    S = STATE
    if idx < 0 or idx >= len(S["images"]):
        return

    S["idx"] = idx
    S["raw"] = cv2.imread(S["images"][idx])
    if S["raw"] is None:
        return
    S["h"], S["w"] = S["raw"].shape[:2]
    S["boxes"] = load_label(S["images"][idx])
    S["modified"] = False
    S["drawing"] = False
    render()


def render():
    """重绘"""
    S = STATE
    if S["raw"] is None:
        return
    img = S["raw"].copy()

    for b in S["boxes"]:
        cls_id = int(b[0])
        cx, cy, bw, bh = b[1:]
        x1 = int((cx - bw / 2) * S["w"])
        y1 = int((cy - bh / 2) * S["h"])
        x2 = int((cx + bw / 2) * S["w"])
        y2 = int((cy + bh / 2) * S["h"])
        color = COLORS[cls_id % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        name = S["classes"][cls_id] if cls_id < len(S["classes"]) else str(cls_id)
        cv2.putText(img, name, (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 正在绘制中的框
    if S["drawing"]:
        cv2.rectangle(img, S["pt1"], S["pt2"], (0, 0, 255), 1)

    # 信息栏
    total = len(S["images"])
    name = os.path.basename(S["images"][S["idx"]])
    lines = [
        f"Image {S['idx']+1}/{total}: {name}",
        f"Boxes: {len(S['boxes'])}  Classes: {S['classes']}",
        "[N]ext [P]rev [S]ave [D]elete box [R]eset all [ESC] quit",
    ]
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, S["h"] - 15 - (len(lines)-1-i) * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if S["modified"]:
        cv2.putText(img, "*UNSAVED*", (S["w"] - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    S["frame"] = img


def mouse_callback(event, x, y, flags, param):
    S = STATE
    if S["raw"] is None:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        S["drawing"] = True
        S["pt1"] = (x, y)
        S["pt2"] = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and S["drawing"]:
        S["pt2"] = (x, y)
        render()

    elif event == cv2.EVENT_LBUTTONUP:
        S["drawing"] = False
        S["pt2"] = (x, y)
        # 画框不能太小
        if abs(S["pt2"][0] - S["pt1"][0]) < 5 or abs(S["pt2"][1] - S["pt1"][1]) < 5:
            render()
            return
        # 等待用户按数字键选类别
        print(f"\n  请按数字键 0-{len(S['classes'])-1} 选择类别, 或其他键取消:")
        for i, c in enumerate(S["classes"]):
            print(f"    {i} = {c}")
        print(f"    N = 新建类别")

        render()
        cv2.imshow("YOLO Label", S["frame"])
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == 27:  # ESC
                return
            if ord('0') <= key <= ord('9'):
                cls_id = key - ord('0')
                if cls_id < len(S["classes"]):
                    break
            if key == ord('n') or key == ord('N'):
                new = input("  输入新类别名: ").strip()
                if new and new not in S["classes"]:
                    S["classes"].append(new)
                break
            # 其他键: 取消画框
            render()
            cv2.imshow("YOLO Label", S["frame"])
            return

        # 把像素坐标转成归一化 YOLO 格式
        x1, y1 = S["pt1"]
        x2, y2 = S["pt2"]
        cx = ((x1 + x2) / 2) / S["w"]
        cy = ((y1 + y2) / 2) / S["h"]
        bw = abs(x2 - x1) / S["w"]
        bh = abs(y2 - y1) / S["h"]
        S["boxes"].append([float(cls_id), cx, cy, bw, bh])
        S["modified"] = True
        print(f"  [+] {S['classes'][cls_id]}: cx={cx:.3f} cy={cy:.3f} w={bw:.3f} h={bh:.3f}")
        render()


def main():
    parser = argparse.ArgumentParser(description="YOLO 图像标注工具")
    parser.add_argument("--dir", type=str, default="./dataset/images",
                        help="图片目录")
    args = parser.parse_args()

    IMG_DIR = args.dir
    if not os.path.isdir(IMG_DIR):
        print(f"创建目录: {IMG_DIR}")
        os.makedirs(IMG_DIR, exist_ok=True)

    # 读取已有类别
    cls_file = os.path.join(IMG_DIR, "..", "classes.txt")
    if os.path.exists(cls_file):
        with open(cls_file) as f:
            STATE["classes"] = [l.strip() for l in f if l.strip()]

    # 扫描图片
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    STATE["images"] = []
    for ext in exts:
        STATE["images"].extend(glob.glob(os.path.join(IMG_DIR, ext)))
    STATE["images"] = sorted(STATE["images"])

    if not STATE["images"]:
        print(f"\n[警告] {IMG_DIR}/ 下没有图片文件")
        print("请先运行 yolo_capture.py 采集图片, 或将图片放入该目录")
        input("按 Enter 退出...")
        return

    print(f"\n找到 {len(STATE['images'])} 张图片")
    print(f"类别: {STATE['classes']}")
    print("=" * 50)
    print("操作: 鼠标拖拽画框 | N/P 切换图片 | S 保存 | D 删框 | ESC 退出")
    print("=" * 50)

    cv2.namedWindow("YOLO Label")
    cv2.setMouseCallback("YOLO Label", mouse_callback)
    load_image(0)

    while True:
        S = STATE
        if S["frame"] is not None:
            cv2.imshow("YOLO Label", S["frame"])

        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC
            if S["modified"]:
                save_label(S["images"][S["idx"]], S["boxes"], S["classes"])
                print(f"  自动保存: {os.path.basename(S['images'][S['idx']])}")
            break
        elif key == ord('n') or key == ord('N'):
            if S["modified"]:
                save_label(S["images"][S["idx"]], S["boxes"], S["classes"])
                print(f"  已保存")
            load_image(S["idx"] + 1)
        elif key == ord('p') or key == ord('P'):
            if S["modified"]:
                save_label(S["images"][S["idx"]], S["boxes"], S["classes"])
                print(f"  已保存")
            load_image(S["idx"] - 1)
        elif key == ord('s') or key == ord('S'):
            save_label(S["images"][S["idx"]], S["boxes"], S["classes"])
            S["modified"] = False
            print(f"  已保存: {os.path.basename(S['images'][S['idx']])}")
            render()
        elif key == ord('d') or key == ord('D'):
            if S["boxes"]:
                removed = S["boxes"].pop()
                S["modified"] = True
                print(f"  已删除框: cls={int(removed[0])}")
                render()
        elif key == ord('r') or key == ord('R'):
            S["boxes"].clear()
            S["modified"] = True
            print(f"  已清除所有框")
            render()

    cv2.destroyAllWindows()
    # 确保退出前保存
    if STATE["modified"]:
        save_label(STATE["images"][STATE["idx"]], STATE["boxes"], STATE["classes"])
    print("标注结束")


if __name__ == "__main__":
    main()
