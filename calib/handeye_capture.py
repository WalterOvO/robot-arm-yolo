"""
眼在手上 (eye-in-hand) 标定 —— 数据采集
控制机械臂依次移动到标定姿态，拍照并记录末端 SE(3) 位姿。

使用方式:
  python handeye_capture.py                     # 内置姿态
  python handeye_capture.py --poses poses.json  # 自定义姿态文件
  python handeye_capture.py --start 5           # 从第5个姿态断点续采
  python handeye_capture.py --alpha -55         # 指定夹爪角度 (默认-45)
"""

import cv2
import numpy as np
import os
import time
import json
import csv
import argparse

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import RobotSerial

# ============================================================
# 配置
# ============================================================
CHESSBOARD = (8, 7)
SAVE_DIR = "./handeye_images"
CAMERA_ID = 0
ROBOT_PORT = "COM7"
SETTLE_TIME = 2.5            # 机械臂到位后稳定时间 (秒)
ALPHA_DEFAULT = -45           # 夹爪接近角 (度), -25~-65 推荐

os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# 前进运动学 — 从 (x,y,z,alpha) 推导末端 SE(3) 位姿
# ============================================================
def fk_end_effector_pose(x, y, z, alpha_deg):
    """
    末端执行器在基座坐标系下的位姿 (eye-in-hand 的 R_gripper2base / t_gripper2base)。

    臂平面: 过 Z 轴、与 XY 平面夹角 theta6 的竖直平面。
    末端 Z 轴 (接近方向) 在臂平面内, 与水平面夹角 alpha。
    """
    alpha = np.deg2rad(alpha_deg)
    theta6 = np.arctan2(x, y)

    hx, hy = np.sin(theta6), np.cos(theta6)

    Z = np.array([np.cos(alpha) * hx, np.cos(alpha) * hy, np.sin(alpha)])
    Y = np.array([np.cos(theta6), -np.sin(theta6), 0.0])
    X = np.cross(Y, Z)

    R = np.column_stack([X, Y, Z])
    t = np.array([[x], [y], [z]], dtype=np.float64)

    return R, t


# ============================================================
# 默认标定姿态
# ============================================================
def build_default_poses():
    poses = []
    for z in [90, 110, 140]:
        for y in [100, 120, 140, 170]:
            for x in [-30, -15, 0, 15, 30]:
                for alpha in [-35, -45, -55]:
                    r = (x*x + y*y) ** 0.5
                    if r > 180 and z > 100:
                        continue
                    if r > 150 and z > 130:
                        continue
                    poses.append({"x": float(x), "y": float(y),
                                  "z": float(z), "alpha": alpha})

    extras = [
        {"x": 0, "y": 100, "z": 160, "alpha": -25},
        {"x": 0, "y": 100, "z": 70, "alpha": -65},
        {"x": -60, "y": 90, "z": 100, "alpha": -45},
        {"x": 60, "y": 90, "z": 100, "alpha": -45},
        {"x": 0, "y": 180, "z": 90, "alpha": -45},
        {"x": 0, "y": 70, "z": 120, "alpha": -45},
    ]
    poses.extend(extras)
    return poses


def load_poses_from_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "poses" in data:
        return data["poses"]
    return data


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="眼在手上标定数据采集")
    parser.add_argument("--poses", type=str, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--alpha", type=int, default=ALPHA_DEFAULT)
    parser.add_argument("--port", type=str, default=ROBOT_PORT)
    parser.add_argument("--camera", type=int, default=CAMERA_ID)
    parser.add_argument("--settle", type=float, default=SETTLE_TIME)
    args = parser.parse_args()

    # ---- 加载姿态 ----
    if args.poses:
        all_poses = load_poses_from_json(args.poses)
        print(f"从文件加载 {len(all_poses)} 个标定姿态")
    else:
        all_poses = build_default_poses()
        print(f"生成 {len(all_poses)} 个默认标定姿态")

    for p in all_poses:
        p.setdefault("alpha", args.alpha)

    all_poses = all_poses[args.start:]
    print(f"从第 {args.start} 个开始, 共 {len(all_poses)} 个姿态待采集")

    # ---- 连接机械臂 ----
    print(f"\n连接机械臂 ({args.port})...")
    robot = RobotSerial(args.port)
    robot.connect()

    # ---- 打开摄像头 ----
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        robot.close()
        raise RuntimeError(f"无法打开摄像头 (id={args.camera})")

    # ---- 清空旧数据 ----
    import glob as _g
    for f in _g.glob(os.path.join(SAVE_DIR, "*.jpg")): os.remove(f)
    for f in _g.glob(os.path.join(SAVE_DIR, "poses.csv")): os.remove(f)

    # ---- CSV ----
    csv_path = os.path.join(SAVE_DIR, "poses.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "image", "x_mm", "y_mm", "z_mm", "alpha_deg",
        "r11", "r12", "r13",
        "r21", "r22", "r23",
        "r31", "r32", "r33",
    ])

    print("\n" + "=" * 60)
    print("开始采集 — ESC 可中途退出")
    print("=" * 60)

    success = 0
    try:
        for i, pose in enumerate(all_poses):
            x, y, z = pose["x"], pose["y"], pose["z"]
            alpha = pose.get("alpha", args.alpha)

            pose_index = args.start + i  # 图片编号=姿态索引, 永不

            print(f"\n[{i+1}/{len(all_poses)}] "
                  f"目标 ({x:.0f}, {y:.0f}, {z:.0f}) alpha={alpha}")

            # 1) 检查可达性
            pwm = robot.inverse_kinematics(x, y, z, alpha)
            if pwm is None:
                print(f"  [跳过] 不可达")
                continue

            # 2) 移动机械臂
            print(f"  移动中...")
            ok_move = robot.move_to(x, y, z, time_ms=1500, alpha=alpha)
            if not ok_move:
                print(f"  [跳过] 移动失败")
                continue

            time.sleep(args.settle)

            # 3) 清缓冲 + 拍照
            for _ in range(3):
                cap.read()
            ret, frame = cap.read()
            if not ret:
                print("  [跳过] 摄像头读帧失败")
                continue

            # 4) 棋盘检测
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, CHESSBOARD, None)

            if not found:
                print(f"  [跳过] 未检测到棋盘")
                continue

            # 5) 保存
            img_name = f"handeye_{pose_index:04d}.jpg"
            cv2.imwrite(os.path.join(SAVE_DIR, img_name), frame)

            R, t = fk_end_effector_pose(x, y, z, alpha)
            writer.writerow(
                [img_name, x, y, z, alpha] + R.flatten().tolist()
            )
            csv_file.flush()

            tag = "OK" if found else "NO_CHESS"
            if found:
                success += 1
            print(f"  [{tag}] → {img_name}")

            # 6) 预览
            display = frame.copy()
            if found:
                cv2.drawChessboardCorners(display, CHESSBOARD, corners, found)
            cv2.putText(display, f"#{pose_index} ({x:.0f},{y:.0f},{z:.0f}) a={alpha}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("HandEye Capture", display)
            if cv2.waitKey(1) & 0xFF == 27:
                print("\n用户中断 (ESC)")
                break

    except KeyboardInterrupt:
        print("\n用户中断 (Ctrl+C)")
    finally:
        csv_file.close()
        cap.release()
        cv2.destroyAllWindows()
        robot.close()

    print(f"\n{'='*60}")
    print(f"采集完毕 | 棋盘可见: {success}")
    print(f"图片目录: {SAVE_DIR}/")
    print(f"位姿记录: {csv_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
