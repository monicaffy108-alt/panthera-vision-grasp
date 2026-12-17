"""
Panthera-HT 机械臂控制模板
============================
基于高擎动力官方 SDK 的控制接口封装
官方文档：https://hightorque.cn/Panthera-HT_Hub/guide.html
GitHub：https://github.com/HighTorque-Robotics/Panthera-HT_Main

使用前需要：
1. 下载 SDK：git clone https://github.com/HighTorque-Robotics/Panthera-HT_Main.git
2. 安装 panthera_python 的依赖
3. 连接机械臂（USB 或网口）
"""
import time
import numpy as np

# 注意：实际使用时需要把 SDK 里的 Panthera_lib 加到路径
# import sys
# sys.path.append("path/to/Panthera-HT_SDK/panthera_python/scripts")
# from Panthera_lib.Panthera import Panthera


class ArmController:
    """机械臂控制器封装（模板，需要根据实际 SDK API 调整）"""

    def __init__(self, ip="192.168.1.100", port=8080):
        self.ip = ip
        self.port = port
        self.robot = None
        self.is_connected = False

    def connect(self):
        """连接机械臂"""
        print(f"正在连接机械臂 {self.ip}:{self.port}...")
        # TODO: 实际连接代码
        # self.robot = Panthera(self.ip, self.port)
        # self.robot.connect()
        print("⚠️  这是模板代码，请填入实际的连接方式")
        self.is_connected = True
        print("✅ 机械臂已连接")

    def enable(self):
        """使能电机"""
        print("使能电机...")
        # self.robot.enable()
        time.sleep(1)
        print("✅ 电机已使能")

    def go_home(self):
        """回到零位"""
        print("回到零位...")
        # self.robot.set_zero()
        time.sleep(3)
        print("✅ 已到零位")

    def get_joint_angles(self):
        """获取当前关节角度，返回 6 个关节的角度（弧度）"""
        # return self.robot.get_joint_angles()
        return np.zeros(6)

    def get_end_pose(self):
        """获取末端位姿 [x, y, z, rx, ry, rz]"""
        # return self.robot.get_end_pose()
        return [0, 0, 0, 0, 0, 0]

    def move_joint(self, joint_angles, speed=0.5):
        """
        关节空间移动
        joint_angles: 6 个关节角度（弧度）的列表
        speed: 速度比例 0-1
        """
        print(f"移动到关节角度: {np.degrees(joint_angles)}")
        # self.robot.move_joint(joint_angles, speed=speed)
        time.sleep(2)
        print("✅ 到达目标位置")

    def move_cartesian(self, x, y, z, rx=0, ry=0, rz=0, speed=0.5):
        """
        笛卡尔空间直线移动
        x, y, z: 目标位置（mm）
        rx, ry, rz: 目标姿态（弧度）
        """
        print(f"直线移动到: x={x}, y={y}, z={z}")
        # self.robot.move_cartesian(x, y, z, rx, ry, rz, speed=speed)
        time.sleep(2)
        print("✅ 到达目标位置")

    def open_gripper(self):
        """打开夹爪"""
        print("打开夹爪...")
        # self.robot.set_gripper(100)  # 开度百分比
        time.sleep(0.5)
        print("✅ 夹爪已打开")

    def close_gripper(self):
        """关闭夹爪"""
        print("关闭夹爪...")
        # self.robot.set_gripper(0)
        time.sleep(0.5)
        print("✅ 夹爪已关闭")

    def pick_and_place(self, pick_x, pick_y, pick_z, place_x, place_y, place_z, lift_height=50):
        """
        抓取并放置
        pick_x/y/z: 抓取位置
        place_x/y/z: 放置位置
        lift_height: 抬起高度（mm）
        """
        print("\n========== 开始抓取流程 ==========")

        # 1. 移动到抓取点上方
        print("1. 移动到抓取点上方")
        self.move_cartesian(pick_x, pick_y, pick_z + lift_height)

        # 2. 打开夹爪
        print("2. 打开夹爪")
        self.open_gripper()

        # 3. 下降到抓取位置
        print("3. 下降到抓取位置")
        self.move_cartesian(pick_x, pick_y, pick_z, speed=0.3)

        # 4. 闭合夹爪
        print("4. 闭合夹爪")
        self.close_gripper()

        # 5. 抬起
        print("5. 抬起物体")
        self.move_cartesian(pick_x, pick_y, pick_z + lift_height)

        # 6. 移动到放置点上方
        print("6. 移动到放置点上方")
        self.move_cartesian(place_x, place_y, place_z + lift_height)

        # 7. 下降到放置位置
        print("7. 下降到放置位置")
        self.move_cartesian(place_x, place_y, place_z, speed=0.3)

        # 8. 打开夹爪，放下
        print("8. 放下物体")
        self.open_gripper()

        # 9. 抬起
        print("9. 抬起")
        self.move_cartesian(place_x, place_y, place_z + lift_height)

        print("========== 抓取完成 ==========\n")

    def disconnect(self):
        """断开连接"""
        if self.robot:
            # self.robot.disconnect()
            pass
        self.is_connected = False
        print("机械臂已断开")


# ==================== 测试代码 ====================
if __name__ == "__main__":
    arm = ArmController()
    arm.connect()
    arm.enable()
    arm.go_home()

    # 测试抓取流程（假数据）
    arm.pick_and_place(
        pick_x=200, pick_y=0, pick_z=50,
        place_x=200, place_y=100, place_z=50
    )

    arm.go_home()
    arm.disconnect()
