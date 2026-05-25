# coord_move.py — 交互式坐标输入，控制机械臂移动
import sys
import time

# 修复 Windows 中文显示
if sys.platform == 'win32':
    sys.stdout = open(sys.stdout.fileno(), 'w', encoding='utf-8', errors='replace')

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import RobotSerial

def parse_coords(line):
    """解析坐标字符串，支持空格/逗号分隔，如 '10 20 30' 或 '10,20,30'"""
    line = line.replace(',', ' ')
    parts = line.strip().split()
    if len(parts) != 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def main():
    print("=" * 50)
    print("  机械臂坐标控制程序")
    print("=" * 50)

    port = input("串口号 (默认 COM7): ").strip()
    if not port:
        port = 'COM7'

    robot = RobotSerial(port)
    robot.connect()

    print("\n指令说明:")
    print("  输入坐标: x y z   (如: 0 120 100)")
    print("  输入: home       回到原点")
    print("  输入: q/quit     退出")
    print("=" * 50)

    while True:
        try:
            raw = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出")
            break

        if not raw:
            continue

        raw_lower = raw.lower()

        if raw_lower in ('q', 'quit', 'exit'):
            break

        if raw_lower == 'home':
            robot.home()
            time.sleep(2)
            continue

        coords = parse_coords(raw)
        if coords is None:
            print("  格式错误，请输入: x y z")
            continue

        x, y, z = coords
        robot.move_to(x, y, z)
        time.sleep(2)

    robot.close()
    print("程序已退出")


if __name__ == "__main__":
    main()
