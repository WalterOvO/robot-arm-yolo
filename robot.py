# test_ik_move.py
import serial
import time
import math

class RobotSerial:
    """机械臂串口控制类"""
    
    def __init__(self, port='COM7', baud=115200):
        self.port = port
        self.baud = baud
        self.ser = None
        
        # 机械臂参数 (放大10倍)
        self.L0 = 1000
        self.L1 = 1050
        self.L2 = 880
        self.L3 = 1550
        self.pi = 3.1415926
        
        # ========== 添加缺失的属性 ==========
        # PWM 范围
        self.servo_min_pwm = 500
        self.servo_max_pwm = 2500
        self.servo_center_pwm = 1500
        
        # 运动时间 (ms)
        self.move_time = 1500

        # 位置追踪: 记录最后一次成功移动的目标坐标
        self.last_x = 0.0
        self.last_y = 90.0    # home 位置
        self.last_z = 150.0
        self.last_alpha = -45.0
    
    def connect(self):
        """连接并激活 STM32"""
        self.ser = serial.Serial(self.port, self.baud, timeout=1)
        time.sleep(1)
        
        # 清空缓冲区
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        
        # DTR/RTS 信号激活 STM32
        self.ser.setRTS(False)
        self.ser.setDTR(False)
        time.sleep(0.1)
        self.ser.setRTS(True)
        self.ser.setDTR(True)
        time.sleep(0.1)
        self.ser.setRTS(False)
        self.ser.setDTR(False)
        
        print("等待机械臂初始化...")
        time.sleep(2)
        
        print(f"[OK] 机械臂已连接")
        return self
    
    def angle_to_pwm(self, angle):
        """
        角度转 PWM 脉宽
        参数: angle - 角度值 (-135° ~ 135°)
        返回: PWM值 (500 ~ 2500)
        """
        pwm = self.servo_center_pwm + (2000.0 * angle / 270.0)
        return int(max(self.servo_min_pwm, min(self.servo_max_pwm, pwm)))
    
    def inverse_kinematics(self, x, y, z, alpha=-45):
        """
        逆运动学求解
        
        参数:
            x, y: 平面坐标 (mm)
            z: 高度坐标 (mm)
            alpha: 爪子与水平面夹角 (-25° ~ -65° 推荐)
        
        返回:
            [pwm0, pwm1, pwm2, pwm3] 或 None (不可达)
        """
        # 放大10倍提高计算精度
        x = x * 10
        y = y * 10
        z = z * 10
        
        l0 = float(self.L0)
        l1 = float(self.L1)
        l2 = float(self.L2)
        l3 = float(self.L3)
        
        # ========== 关节0 (旋转底座) ==========
        if y == 0:
            if x > 0:
                theta6 = 90.0
            elif x < 0:
                theta6 = -90.0
            else:
                theta6 = 0.0
        else:
            theta6 = math.atan2(x, y) * 270.0 / self.pi
        
        # ========== 投影到平面 ==========
        y_proj = math.sqrt(x*x + y*y)
        y_proj = y_proj - l3 * math.cos(alpha * self.pi / 180.0)
        z_proj = z - l0 - l3 * math.sin(alpha * self.pi / 180.0)
        
        # 可达性检查
        if z_proj < -l0:
            return None
        
        distance = math.sqrt(y_proj*y_proj + z_proj*z_proj)
        if distance > (l1 + l2):
            return None
        
        # ========== 关节1 (大臂) ==========
        ccc = math.acos(y_proj / math.sqrt(y_proj*y_proj + z_proj*z_proj))
        
        denominator = 2 * l1 * math.sqrt(y_proj*y_proj + z_proj*z_proj)
        if denominator == 0:
            return None
        
        bbb = (y_proj*y_proj + z_proj*z_proj + l1*l1 - l2*l2) / denominator
        
        if bbb > 1 or bbb < -1:
            return None
        
        zf_flag = -1 if z_proj < 0 else 1
        theta5 = (ccc * zf_flag + math.acos(bbb)) * 180.0 / self.pi
        
        if theta5 > 180.0 or theta5 < 0.0:
            return None
        
        # ========== 关节2 (小臂) ==========
        denominator = 2 * l1 * l2
        if denominator == 0:
            return None
        
        aaa = -(y_proj*y_proj + z_proj*z_proj - l1*l1 - l2*l2) / denominator
        
        if aaa > 1 or aaa < -1:
            return None
        
        theta4 = 180.0 - math.acos(aaa) * 180.0 / self.pi
        
        if theta4 > 135.0 or theta4 < -135.0:
            return None
        
        # ========== 关节3 (爪子) ==========
        theta3 = alpha - theta5 + theta4
        
        if theta3 > 90.0 or theta3 < -90.0:
            return None
        
        # ========== 转换角度到舵机坐标系 ==========
        servo_angle0 = theta6
        servo_angle1 = theta5 - 90
        servo_angle2 = theta4
        servo_angle3 = theta3
        
        # 转换为 PWM
        servo_pwm0 = self.angle_to_pwm(servo_angle0)
        servo_pwm1 = self.angle_to_pwm(servo_angle1)
        servo_pwm2 = self.angle_to_pwm(servo_angle2)
        servo_pwm3 = self.angle_to_pwm(servo_angle3)
        
        return [servo_pwm0, servo_pwm1, servo_pwm2, servo_pwm3]
    
    def find_best_alpha(self, x, y, z):
        best_alpha = -45  # 默认值
        found = False
        
        for alpha in range(0, -136, -1):
            if self.inverse_kinematics(x, y, z, alpha) is not None:
                best_alpha = alpha
                found = True
        
        if not found:
            print(f"  [Warning] 未找到有效角度，使用默认 -45°")
        
        return best_alpha
    
    def send_command(self, pwm_list, time_ms=None):
        if self.ser is None:
            print("[ERROR] 串口未连接")
            return False
        
        if time_ms is None:
            time_ms = self.move_time
        
        # 指令格式 (兼容 OpenMV)
        # {#000P1500T1500!#001P1800T1500!#002P1200T1500!#003P900T1500!}
        cmd = f'{{#000P{pwm_list[0]:0>4d}T{time_ms:0>4d}!#001P{pwm_list[1]:0>4d}T{time_ms:0>4d}!#002P{pwm_list[2]:0>4d}T{time_ms:0>4d}!#003P{pwm_list[3]:0>4d}T{time_ms:0>4d}!}}'
        
        self.ser.write(cmd.encode())
        print(f"  [CMD] {cmd[:50]}...")
        
        return True
    
    def move_to(self, x, y, z, time_ms=1500, alpha=None):
        print(f"\n>> 移动到: ({x:.1f}, {y:.1f}, {z:.1f})")

        # 寻找最佳角度
        if alpha is None:
            alpha = self.find_best_alpha(x, y, z)
            print(f"  [IK] 最佳爪子角度: {alpha}°")

        # 逆解计算
        pwm = self.inverse_kinematics(x, y, z, alpha)

        if pwm is None:
            print(f"  [ERROR] 目标点不可达")
            return False

        print(f"  [IK] PWM: S0={pwm[0]}, S1={pwm[1]}, S2={pwm[2]}, S3={pwm[3]}")
        print(f"  [IK] 等效角度: {self.pwm_to_angle(pwm[0]):.1f}°, {self.pwm_to_angle(pwm[1]):.1f}°, {self.pwm_to_angle(pwm[2]):.1f}°, {self.pwm_to_angle(pwm[3]):.1f}°")

        # 发送指令
        ok = self.send_command(pwm, time_ms)

        # 追踪位置
        if ok:
            self.last_x = float(x)
            self.last_y = float(y)
            self.last_z = float(z)
            self.last_alpha = float(alpha)
        return ok

    def get_position(self):
        """返回最后一次成功移动的目标坐标"""
        return self.last_x, self.last_y, self.last_z, self.last_alpha
    
    def pwm_to_angle(self, pwm):
        """PWM 转角度 (用于调试)"""
        angle = (pwm - self.servo_center_pwm) * 270.0 / 2000.0
        return angle
    
    def home(self, time_ms=1500):
        """机械臂归位"""
        print("\n>> 机械臂归位")
        ok = self.move_to(0, 90, 150, time_ms)
        if ok:
            self.last_x, self.last_y, self.last_z = 0.0, 90.0, 150.0
            self.last_alpha = -45.0
        return ok
    
    def grip(self, close=True, time_ms=500):
        """
        控制机械爪
        
        参数:
            close: True-闭合抓取, False-张开释放
            time_ms: 运动时间
        """
        pwm = 1800 if close else 1200  # 根据实际舵机方向调整
        cmd = f'{{#005P{pwm:0>4d}T{time_ms:0>4d}!}}'
        self.ser.write(cmd.encode())
        print(f"  [GRIP] {'闭合' if close else '张开'} (PWM={pwm})")
        return True
    
    def rotate_wrist(self, pwm=1500, time_ms=500):
        """
        旋转手腕 (舵机4)
        
        参数:
            pwm: PWM值 (500-2500, 1500为中间)
            time_ms: 运动时间
        """
        cmd = f'{{#004P{pwm:0>4d}T{time_ms:0>4d}!}}'
        self.ser.write(cmd.encode())
        print(f"  [WRIST] 旋转 PWM={pwm}")
        return True
    
    def wait_for_complete(self, timeout_ms=5000):
        """等待机械臂运动完成 (需要STM32返回完成信号)"""
        # 如果没有反馈信号，直接延时
        time.sleep(self.move_time / 1000.0)
        return True
    
    def close(self):
        """关闭串口连接"""
        if self.ser:
            self.ser.close()
            print("\n[OK] 串口已关闭")