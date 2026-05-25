"""
眼在手上 (eye-in-hand) 标定 —— 求解 T_cam_ee
读取采集的图片 + CSV, solvePnP 求棋盘位姿, calibrateHandEye 求解外参。

输入:  handeye_images/  +  calib_result.npz
输出:  handeye_result.npz  (含 T_cam_ee 矩阵)
"""

import cv2
import numpy as np
import csv
import os

# ============================================================
# 配置
# ============================================================
CHESSBOARD = (8, 7)
SQUARE_SIZE = 8.0                # 棋盘格边长 (mm), 与采集脚本一致
IMAGE_DIR = "./handeye_images"
CALIB_FILE = "calib_result.npz"  # 相机内参

# 手眼标定方法 (全部尝试, 自动选最优)
METHODS = {
    "Tsai":       cv2.CALIB_HAND_EYE_TSAI,
    "Park":       cv2.CALIB_HAND_EYE_PARK,
    "Horaud":     cv2.CALIB_HAND_EYE_HORAUD,
    "Andreff":    cv2.CALIB_HAND_EYE_ANDREFF,
    "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


# ============================================================
# 工具函数
# ============================================================
def load_camera():
    """加载相机内参"""
    d = np.load(CALIB_FILE)
    return d["K"], d["D"], tuple(d["img_size"])


def load_poses_csv(path):
    """
    读取 CSV → (图片名列表, R_ee_base 列表, t_ee_base 列表)
    每行含 image / x/y/z (mm) / alpha / r11..r33
    """
    imgs, Rs, ts = [], [], []
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            imgs.append(row["image"])
            Rs.append(np.array([
                [float(row[k]) for k in ["r11", "r12", "r13"]],
                [float(row[k]) for k in ["r21", "r22", "r23"]],
                [float(row[k]) for k in ["r31", "r32", "r33"]],
            ]))
            ts.append(np.array([[float(row["x_mm"])],
                                [float(row["y_mm"])],
                                [float(row["z_mm"])]]))
    return imgs, Rs, ts


def detect_board(img_path, K, D):
    """检测棋盘并 solvePnP, 返回 (R_target2cam, t_target2cam) 或 (None, None)"""
    img = cv2.imread(img_path)
    if img is None:
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, CHESSBOARD,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH
              + cv2.CALIB_CB_NORMALIZE_IMAGE
              ,
    )
    if not found:
        return None, None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    objp = np.zeros((CHESSBOARD[0] * CHESSBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, D)
    if not ok:
        return None, None

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec


def pose_error(R_cam_ee, t_cam_ee, R_ee_base, t_ee_base, R_tgt_cam, t_tgt_cam):
    """
    评估一对姿态的 AX=XB 残差 (eye-in-hand):
      A = inv(T_ee(i)) * T_ee(j)      (基座看末端的相对运动)
      B = inv(T_tgt(i)) * T_tgt(j)    (相机看标定板的相对运动)
    """
    n = len(R_ee_base)
    residuals = []
    for i in range(n):
        for j in range(i + 1, n):
            # A = T_ee_j^{-1} * T_ee_i
            R_ji = R_ee_base[j].T @ R_ee_base[i]
            t_ji = R_ee_base[j].T @ (t_ee_base[i] - t_ee_base[j])

            # B = T_tgt_j^{-1} * T_tgt_i
            R_tgt_ji = R_tgt_cam[j].T @ R_tgt_cam[i]
            t_tgt_ji = R_tgt_cam[j].T @ (t_tgt_cam[i] - t_tgt_cam[j])

            # AX
            AX_R = R_ji @ R_cam_ee
            AX_t = R_ji @ t_cam_ee + t_ji

            # XB
            XB_R = R_cam_ee @ R_tgt_ji
            XB_t = R_cam_ee @ t_tgt_ji + t_cam_ee

            residuals.append((
                np.linalg.norm(AX_R - XB_R, 'fro'),   # 旋转残差
                np.linalg.norm(AX_t - XB_t),           # 平移残差 (mm)
            ))
    return np.array(residuals)


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("眼在手上标定  (eye-in-hand)")
    print("=" * 60)

    # 1) 加载相机内参
    print(f"\n[1/4] 加载相机内参: {CALIB_FILE}")
    K, D, img_size = load_camera()
    print(f"  图像尺寸: {img_size}")
    print(f"  fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")

    # 2) 加载末端位姿
    csv_path = os.path.join(IMAGE_DIR, "poses.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到 {csv_path}, 请先运行 handeye_capture.py")

    print(f"\n[2/4] 加载末端位姿: {csv_path}")
    img_names, R_ee_all, t_ee_all = load_poses_csv(csv_path)
    print(f"  共 {len(img_names)} 个姿态")

    # 3) solvePnP — 检测棋盘, 提取相机-标定板位姿
    print(f"\n[3/4] solvePnP 检测标定板位姿...")
    R_ee, t_ee = [], []
    R_tgt, t_tgt = [], []
    valid_names = []

    for i, name in enumerate(img_names):
        path = os.path.join(IMAGE_DIR, name)
        R_tc, t_tc = detect_board(path, K, D)
        tag = "OK" if R_tc is not None else "SKIP"
        if R_tc is not None:
            R_ee.append(R_ee_all[i])
            t_ee.append(t_ee_all[i])
            R_tgt.append(R_tc)
            t_tgt.append(t_tc)
            valid_names.append(name)
        print(f"  [{i+1:3d}/{len(img_names)}] [{tag}] {name}")

    n = len(R_ee)
    print(f"\n  有效姿态: {n} / {len(img_names)}")
    if n < 4:
        raise RuntimeError(f"至少需 4 对有效姿态, 当前仅 {n} 对")

    # 4) 手眼标定 — 试遍所有方法, 选最优
    print(f"\n[4/4] calibrateHandEye (eye-in-hand)...")
    best_name, best_R, best_t, best_err = None, None, None, float("inf")

    for name, flag in METHODS.items():
        try:
            R_cam_ee, t_cam_ee = cv2.calibrateHandEye(
                R_ee, t_ee, R_tgt, t_tgt, method=flag,
            )
            res = pose_error(R_cam_ee, t_cam_ee, R_ee, t_ee, R_tgt, t_tgt)
            avg_t = np.mean(res[:, 1])
            print(f"  {name:12s}  |  旋转残差={np.mean(res[:,0]):.5f}  "
                  f"平移残差={avg_t:.3f} mm  {'★' if avg_t < best_err else ''}")
            if avg_t < best_err:
                best_err = avg_t
                best_name = name
                best_R = R_cam_ee
                best_t = t_cam_ee
        except cv2.error as e:
            print(f"  {name:12s}  |  失败 — {e}")

    if best_R is None:
        raise RuntimeError("所有方法均失败, 请检查数据质量")

    # ============================================================
    # 输出结果
    # ============================================================
    T_cam_ee = np.eye(4)
    T_cam_ee[:3, :3] = best_R
    T_cam_ee[:3, 3:4] = best_t

    T_ee_cam = np.eye(4)
    T_ee_cam[:3, :3] = best_R.T
    T_ee_cam[:3, 3:4] = -best_R.T @ best_t

    print(f"\n{'='*60}")
    print(f"最优方法: {best_name}  平移残差={best_err:.3f} mm")
    print(f"{'='*60}")
    print(f"\nT_cam_ee  (相机在末端坐标系下):\n{T_cam_ee}")
    print(f"\nT_ee_cam  (末端在相机坐标系下):\n{T_ee_cam}")

    # 保存
    out = "handeye_result.npz"
    np.savez(out,
             T_cam_ee=T_cam_ee,
             T_ee_cam=T_ee_cam,
             R_cam_ee=best_R,
             t_cam_ee=best_t,
             method=best_name,
             error_mm=best_err,
             num_poses=n,
             valid_names=valid_names,
             K=K, D=D, img_size=img_size,
             )
    print(f"\n已保存: {out}")

    # 使用说明
    print(f"""
{'='*60}
使用示例
{'='*60}
import numpy as np

d = np.load("handeye_result.npz")
T_cam_ee = d["T_cam_ee"]   # 4×4, 相机→末端
T_ee_cam = d["T_ee_cam"]   # 4×4, 末端→相机

# 目标在相机下位姿 T_obj_cam (solvePnP 得到)
# → 目标在基座下位姿:
#   T_obj_base = T_ee_base @ T_cam_ee @ T_obj_cam
#
# 相机在基座下位姿 (给定末端位姿 T_ee_base):
#   T_cam_base = T_ee_base @ T_cam_ee
""")


if __name__ == "__main__":
    main()
