"""
YOLO 目标检测 + 位置识别
加载自训练模型, 实时检测物体并输出像素/世界坐标

启动:
  python yolo_position.py
  python yolo_position.py --model train/weights/best.pt
  python yolo_position.py --calib calib_result.npz    # 启用世界坐标估算
  python yolo_position.py --z-plane 50                 # 假设物体在 z=50mm 平面

输入:
  --model   训练好的 YOLO 模型路径
  --calib   相机内参 (calib_result.npz), 用于像素→世界坐标
  --z-plane 物体所在平面高度 (mm, 基座坐标系), 默认 0
  --handeye 手眼标定结果 (handeye_result.npz), 结合末端位姿输出基座坐标
  --log     保存检测结果到文件
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import argparse
import time
import csv
import glob
import json


# ============================================================
def find_best_model():
    """自动查找最新训练模型"""
    candidates = glob.glob("runs/detect/train*/weights/best.pt")
    candidates += glob.glob("train/weights/best.pt")
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return "yolov8n.pt"  # 回退


def load_calib(calib_path):
    d = np.load(calib_path)
    return d["K"], d.get("D", np.zeros(5))


def load_handeye(handeye_path):
    d = np.load(handeye_path)
    return d["T_cam_ee"], d["T_ee_cam"]


def pixel_to_camera(u, v, z_plane, K):
    """
    像素 (u,v) → 相机坐标系 (X,Y,Z)
    假设物体在距离相机 Z=z_plane 的平面 (mm)
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    X = (u - cx) * z_plane / fx
    Y = (v - cy) * z_plane / fy
    Z = z_plane
    return np.array([X, Y, Z]).reshape(3, 1)


def draw_overlay(frame, detections, K=None, z_plane=0):
    """绘制检测框 + 坐标信息"""
    display = frame.copy()
    h, w = frame.shape[:2]

    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cx_px = d["center_px"][0]
        cy_px = d["center_px"][1]
        name = d["class"]
        conf = d["conf"]

        # 框 + 标签
        color = (0, 255, 0)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        cv2.putText(display, label, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # 中心十字
        cv2.drawMarker(display, (cx_px, cy_px), (0, 0, 255),
                       cv2.MARKER_CROSS, 16, 2)

        # 像素坐标
        px_text = f"px:({cx_px},{cy_px})"
        cv2.putText(display, px_text, (cx_px + 12, cy_px - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # 世界坐标 (如果可用)
        if "world_xyz" in d:
            wx, wy, wz = d["world_xyz"]
            cv2.putText(display, f"cam:({wx:.0f},{wy:.0f},{wz:.0f})mm",
                        (cx_px + 12, cy_px + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        if "base_xyz" in d:
            bx, by, bz = d["base_xyz"]
            cv2.putText(display, f"base:({bx:.0f},{by:.0f},{bz:.0f})mm",
                        (cx_px + 12, cy_px + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 128, 0), 1)

    return display


# ============================================================
def main():
# ============================================================
    parser = argparse.ArgumentParser(description="YOLO 目标定位")
    parser.add_argument("--model", type=str, default=None,
                        help="训练好的模型路径 (自动查找)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--calib", type=str, default=None,
                        help="相机内参 calib_result.npz")
    parser.add_argument("--handeye", type=str, default=None,
                        help="手眼标定 handeye_result.npz")
    parser.add_argument("--z-plane", type=float, default=0,
                        help="物体平面高度 (mm), 用于单目测距")
    parser.add_argument("--log", type=str, default=None,
                        help="检测结果保存路径 (CSV)")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    # 加载模型
    model_path = args.model or find_best_model()
    print(f"模型: {model_path}")
    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"类别: {model.names}")

    # 加载标定 (可选)
    K, D = None, np.zeros(5)
    if args.calib and os.path.exists(args.calib):
        K, D = load_calib(args.calib)
        print(f"相机内参: fx={K[0,0]:.1f} fy={K[1,1]:.1f}")

    T_cam_ee = None
    if args.handeye and os.path.exists(args.handeye):
        T_cam_ee, T_ee_cam = load_handeye(args.handeye)
        print(f"手眼标定: 已加载 T_cam_ee")

    # 摄像头
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 {args.camera}")

    # 日志
    log_file = None
    log_writer = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["timestamp", "class", "conf",
                             "px_x", "px_y", "cam_x_mm", "cam_y_mm", "cam_z_mm"])

    print(f"\n{'='*60}")
    print("运行中 — ESC 退出 | S 截图")
    print(f"{'='*60}\n")

    fps = 0
    fps_t0 = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # 去畸变
        if K is not None and D is not None:
            frame = cv2.undistort(frame, K, D)

        h, w = frame.shape[:2]

        # 推理
        results = model.predict(frame, conf=args.conf, iou=0.45, verbose=False)

        # 解析检测结果
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < args.conf:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx_px = (x1 + x2) // 2
                cy_px = (y1 + y2) // 2
                name = r.names.get(cls_id, str(cls_id))

                det = {
                    "class": name, "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "center_px": (cx_px, cy_px),
                }

                # 像素 → 相机坐标
                if K is not None and args.z_plane > 0:
                    det["world_xyz"] = pixel_to_camera(cx_px, cy_px,
                                                       args.z_plane, K).flatten()

                # 像素 → 基座坐标 (需要手眼+末端位姿)
                # 这一步需要实时末端位姿, 此处暂留接口
                # if T_cam_ee is not None:
                #     P_cam = pixel_to_camera(cx_px, cy_px, args.z_plane, K)
                #     P_cam_h = np.vstack([P_cam, [1]])
                #     P_ee = T_cam_ee @ P_cam_h
                #     P_base = T_ee_base @ P_ee    # 需要实时的 T_ee_base
                #     det["base_xyz"] = P_base[:3].flatten()

                detections.append(det)

        # 日志
        if log_writer and detections:
            t_now = time.strftime("%H:%M:%S")
            for d in detections:
                xyz = d.get("world_xyz", [np.nan, np.nan, np.nan])
                log_writer.writerow([
                    t_now, d["class"], f"{d['conf']:.3f}",
                    d["center_px"][0], d["center_px"][1],
                    f"{xyz[0]:.1f}", f"{xyz[1]:.1f}", f"{xyz[2]:.1f}",
                ])

        # 打印
        if detections:
            parts = []
            for d in detections:
                s = f"{d['class']}({d['conf']:.2f}) @ ({d['center_px'][0]},{d['center_px'][1]})"
                if "world_xyz" in d:
                    x, y, z = d["world_xyz"]
                    s += f" → cam({x:.0f},{y:.0f},{z:.0f})mm"
                parts.append(s)
            print(f"\r[{frame_count}] " + " | ".join(parts), end="")

        # FPS
        if frame_count % 10 == 0:
            fps = 10 / (time.time() - fps_t0)
            fps_t0 = time.time()

        # 预览
        if not args.no_preview:
            display = draw_overlay(frame, detections, K, args.z_plane)
            cv2.putText(display, f"FPS:{fps:.1f} conf={args.conf}", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.imshow("YOLO Position", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord('s') or key == ord('S'):
            fname = f"detect_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(fname, display)
            print(f"\n  截图: {fname}")
        if key == ord('+') or key == ord('='):
            args.conf = min(0.95, args.conf + 0.05)
            print(f"\n  置信度: {args.conf:.2f}")
        if key == ord('-'):
            args.conf = max(0.1, args.conf - 0.05)
            print(f"\n  置信度: {args.conf:.2f}")

    cv2.destroyAllWindows()
    cap.release()
    if log_file:
        log_file.close()

    print(f"\n退出, 共处理 {frame_count} 帧")


if __name__ == "__main__":
    main()
