"""
YOLO + 机械臂: 闭环视觉伺服 → 空格对准目标 → 自动抓取+放下

启动:
  python yolo_arm_position.py
  python yolo_arm_position.py --ee-pose 0,100,200,-45

按键:
  空格 = 伺服对准 → 自动抓取 → 自动放下+归位
  M   = 手动输入坐标移动
  B   = 归位
  ESC = 退出
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import argparse
import time
import math
import glob

from robot import RobotSerial


# ============================================================
def find_best_model():
    candidates = glob.glob("train/weights/best.pt")
    candidates += glob.glob("runs/detect/train*/weights/best.pt")
    return max(candidates, key=os.path.getmtime) if candidates else "yolov8n.pt"


# ============================================================
def main():
    parser = argparse.ArgumentParser(description="YOLO → 闭环视觉伺服 → 机械臂移动")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--ee-pose", type=str, default=None,
                        help="末端初始位姿 x,y,z,alpha (mm,度)")
    parser.add_argument("--hover-z", type=float, default=70,
                        help="悬停/下落高度 (mm)")
    parser.add_argument("--port", type=str, default="COM7")
    parser.add_argument("--speed", type=int, default=1500)
    parser.add_argument("--servo-gain", type=float, default=0.3,
                        help="伺服增益 mm/px")
    parser.add_argument("--servo-threshold", type=float, default=20,
                        help="对准阈值 px")
    parser.add_argument("--servo-count", type=int, default=3,
                        help="连续对准帧数")
    parser.add_argument("--flip-y", action="store_true",
                        help="翻转伺服Y方向")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    # ---- 模型 ----
    model_path = args.model or find_best_model()
    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"YOLO: {model_path}  {list(model.names.values())}")

    # ---- 机械臂 ----
    robot = None
    ee_x, ee_y, ee_z, ee_alpha = 0.0, 150.0, 80.0, -45.0
    print(f"连接机械臂 ({args.port})...")
    robot = RobotSerial(args.port)
    robot.connect()

    if args.ee_pose:
        parts = [float(x) for x in args.ee_pose.split(",")]
        print(f"移动到: {parts}")
        robot.move_to(parts[0], parts[1], parts[2],
                      time_ms=args.speed, alpha=parts[3] if len(parts) > 3 else None)
    else:
        print("移动到初始观察位 (0,150,80)...")
        robot.move_to(0, 150, 80, time_ms=2000, alpha=-45)
        time.sleep(2.5)

    ee_x, ee_y, ee_z, ee_alpha = robot.get_position()
    print(f"位姿:({ee_x:.0f},{ee_y:.0f},{ee_z:.0f}) a={ee_alpha:.0f}")
    # 打开夹爪
    robot.grip(close=False)
    print("夹爪已打开")

    # ---- 摄像头 ----
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        robot.close()
        raise RuntimeError(f"无法打开摄像头 {args.camera}")

    # ---- 伺服状态 ----
    servo_target = None   # {"class": str, "stable_count": int}
    servo_aligned = False  # 对准完成, 等待抓取
    action = None          # 异步动作序列: {"steps":[...], "idx":0, "label":"", "wait_until":0}
    grab_verify = False    # 抓取后验证阶段
    grab_target_info = None  # {"class": str, "px": (cx, cy)}
    grab_retry = 0           # 抓取重试次数
    max_retry = 3            # 最大重试次数
    servo_gain = args.servo_gain
    servo_step_max = 4.0   # 单步最大移动 mm (小步防过冲)
    servo_step_min = 1.5   # 单步最小移动 mm
    servo_damping = 0.3    # 阻尼系数 (保守)
    servo_interval = 0.3   # 步间等待秒

    print(f"\n{'='*40}")
    print(f"  伺服 增益={servo_gain:.1f} 阈值={args.servo_threshold}px")
    print(f"  末端:({ee_x:.0f},{ee_y:.0f},{ee_z:.0f}) z_drop={args.hover_z}")
    print(f"  空格=伺服  M=手动  ESC=退出")
    print(f"{'='*40}")

    fc = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        fc += 1
        h, w = frame.shape[:2]
        cx_img, cy_img = w // 2, h // 2  # 画面中心

        # ---- YOLO 检测 ----
        results = model.predict(frame, conf=args.conf, iou=0.45, verbose=False)

        detections = []
        for r in results:
            if r.boxes is None: continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < args.conf: continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx_px = (x1 + x2) // 2
                cy_px = (y1 + y2) // 2
                name = r.names.get(cls_id, str(cls_id))
                detections.append({
                    "class": name, "conf": conf,
                    "center_px": (cx_px, cy_px),
                    "bbox": (x1, y1, x2, y2),
                })

        # ---- 终端输出 ----
        if detections:
            items = [f"{d['class']}({d['conf']:.2f}) px({d['center_px'][0]},{d['center_px'][1]})"
                     for d in detections]
            print(f"\r[{fc}] " + " | ".join(items), end="")

        # ---- 抓取后验证 ----
        if grab_verify and not action and grab_target_info:
            same_class = [d for d in detections
                          if d["class"] == grab_target_info["class"]]
            if same_class:
                # 物体仍在画面中 → 抓取成功
                nearest = min(same_class,
                              key=lambda d: math.hypot(
                                  d["center_px"][0] - grab_target_info["px"][0],
                                  d["center_px"][1] - grab_target_info["px"][1]))
                displ = math.hypot(
                    nearest["center_px"][0] - grab_target_info["px"][0],
                    nearest["center_px"][1] - grab_target_info["px"][1])
                print(f"\n>>> 成功 放下...")
                grab_verify = False
                grab_retry = 0
                action = {"steps": [
                    ("move", 100, 80, 120, 1500),
                    ("wait", 2.0),
                    ("grip", False),
                    ("wait", 1.0),
                    ("move", 0, 150, 80, 1500),
                    ("wait", 2.0),
                ], "idx": 0, "label": "放下+归位", "wait_until": 0}
            else:
                # 物体消失 → 抓取失败
                print(f"\n>>> 失败:目标丢失")
                servo_aligned = False
                grab_verify = False

                grab_retry += 1
                if grab_retry < max_retry:
                    print(f">>> 重试({grab_retry}/{max_retry})")
                    robot.grip(close=False)
                    time.sleep(0.8)
                else:
                    print(f">>> 放弃")
                    robot.grip(close=False)
                    grab_retry = 0
                    grab_target_info = None

        # ---- 异步动作执行 (不阻塞预览) ----
        if action and robot:
            steps = action["steps"]
            while action["idx"] < len(steps):
                cmd = steps[action["idx"]]
                if cmd[0] == "move":
                    if time.time() >= action["wait_until"]:
                        robot.move_to(cmd[1], cmd[2], cmd[3], time_ms=cmd[4])
                        action["wait_until"] = time.time() + cmd[4] / 1000.0 + 0.3
                        action["idx"] += 1
                    break  # 等下一帧
                elif cmd[0] == "wait":
                    if time.time() >= action["wait_until"]:
                        action["wait_until"] = time.time() + cmd[1]
                        action["idx"] += 1
                    break
                elif cmd[0] == "grip":
                    robot.grip(cmd[1])
                    action["idx"] += 1
                else:
                    action["idx"] += 1  # 未知指令跳过
            if action["idx"] >= len(steps):
                for cmd in reversed(steps):
                    if cmd[0] == "move":
                        ee_x, ee_y, ee_z = cmd[1], cmd[2], cmd[3]
                        break
                label = action["label"]
                print(f"\n>>> {label}完成")
                action = None
                if label == "抓取":
                    grab_verify = True
                elif label == "放下+归位":
                    servo_aligned = False
                    grab_target_info = None

        # ---- 伺服步进 ----
        if servo_target and robot:
            match = None
            for d in detections:
                if d["class"] == servo_target["class"]:
                    match = d
                    break
            if not match and detections:
                match = max(detections, key=lambda d: d["conf"])

            if match:
                cx, cy = match["center_px"]
                ex = cx - cx_img   # 像素误差
                ey = cy - cy_img
                dist = math.sqrt(ex*ex + ey*ey)

                if dist <= args.servo_threshold:
                    servo_target["stable_count"] += 1
                    if servo_target["stable_count"] >= args.servo_count:
                        print(f"\n>>> 对准 抓取...")
                        # 保存目标信息用于抓取后验证
                        grab_target_info = {
                            "class": match["class"],
                            "px": match["center_px"]
                        }
                        servo_target = None
                        servo_aligned = True
                        _grab_y = ee_y + 35
                        _grab_x = ee_x
                        action = {"steps": [
                            ("move", _grab_x, _grab_y, 15, 800),
                            ("wait", 1.2),
                            ("grip", True),
                            ("wait", 1.0),
                            ("move", _grab_x, _grab_y, 80, 1000),
                            ("wait", 1.5),
                        ], "idx": 0, "label": "抓取", "wait_until": 0}
                else:
                    servo_target["stable_count"] = 0
                    step = min(max(dist * servo_gain * servo_damping, servo_step_min), servo_step_max)
                    if step > 0.5:
                        norm = step / dist
                        dx = -ex * norm
                        dy = -ey * norm
                        if args.flip_y: dy = -dy
                        nx, ny = ee_x + dx, ee_y + dy
                        print(f"\r  伺服:({ex:.0f},{ey:.0f})px→({dx:.1f},{dy:.1f})mm", end="")
                        robot.move_to(nx, ny, ee_z, time_ms=300)  # alpha自动
                        ee_x, ee_y = nx, ny
                        _, _, _, ee_alpha = robot.get_position()  # 同步alpha
                        time.sleep(servo_interval)
            else:
                servo_target["stable_count"] = 0  # 跟丢, 重置

        # ---- 预览 ----
        if not args.no_preview:
            display = frame.copy()
            for d in detections:
                x1, y1, x2, y2 = d["bbox"]
                cx, cy = d["center_px"]
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, f"{d['class']} {d['conf']:.2f}",
                            (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.drawMarker(display, (cx, cy), (0, 0, 255),
                               cv2.MARKER_CROSS, 14, 2)

            cv2.putText(display,
                        f"({ee_x:.0f}, {ee_y:.0f}, {ee_z:.0f})",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
            cv2.imshow("YOLO Servo", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        if key in (ord('+'), ord('=')): args.conf = min(0.95, args.conf + 0.05)
        if key == ord('-'): args.conf = max(0.1, args.conf - 0.05)

        # ---- 空格: 启动伺服 ----
        if key == ord(' '):
            if detections:
                best = max(detections, key=lambda d: d["conf"])
                servo_target = {"class": best["class"], "stable_count": 0}
                print(f"\n>>> 伺服:{best['class']} "
                      f"({best['center_px'][0]},{best['center_px'][1]})")
            else:
                print(f"\n  无目标")

        # ---- B: 归位 ----
        if key in (ord('b'), ord('B')) and robot and not action:
            print(f"\n>>> 归位")
            action = {"steps": [
                ("move", 0, 150, 80, 1500),
                ("wait", 2.0),
                ("grip", False),
            ], "idx": 0, "label": "归位", "wait_until": 0}
            servo_aligned = False
            servo_target = None

        # ---- V: 转到侧边放下 ----
        if key in (ord('v'), ord('V')) and robot and not action:
            print(f"\n>>> 放下")
            action = {"steps": [
                ("move", 100, 80, 120, 1500),
                ("wait", 2.0),
                ("grip", False),
                ("wait", 1.0),
                ("move", 0, 150, 80, 1500),   # 直接归位
                ("wait", 1.0),
            ], "idx": 0, "label": "放下+归位", "wait_until": 0}
            servo_aligned = False
            servo_target = None

        # ---- C: 抓取 (对准完成后) ----
        if key in (ord('c'), ord('C')) and robot and not action:
            if not servo_aligned:
                print(f"\n  请按空格")
            else:
                servo_aligned = False
                _grab_y = ee_y + 35
                _grab_x = ee_x
                print(f"\n>>> 抓取")
                action = {"steps": [
                    ("move", _grab_x, _grab_y, 15, 800),
                    ("wait", 1.2),
                    ("grip", True),
                    ("wait", 1.0),
                    ("move", _grab_x, _grab_y, 80, 1000),
                    ("wait", 1.5),
                ], "idx": 0, "label": "抓取", "wait_until": 0}

        # ---- M: 手动移动 ----
        if key in (ord('m'), ord('M')):
            raw = input("\n  坐标 x,y,z (默认z=hover): ").strip()
            try:
                parts = [float(p) for p in raw.replace(",", " ").split()]
                if len(parts) == 2:
                    mx, my = parts; mz = args.hover_z
                elif len(parts) == 3:
                    mx, my, mz = parts
                else:
                    print(f"  格式:x,y或x,y,z"); continue
                robot.move_to(mx, my, mz, time_ms=args.speed)
                ee_x, ee_y, ee_z = mx, my, mz
                print(f"  已移动: ({mx:.0f},{my:.0f},{mz:.0f})")
            except ValueError:
                print(f"  格式错误")

    cv2.destroyAllWindows()
    cap.release()
    robot.close()


if __name__ == "__main__":
    main()
