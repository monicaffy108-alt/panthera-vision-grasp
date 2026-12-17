"""
真机机械臂控制模板（现场填）
基于 Panthera-HT 六轴机械臂 SDK
"""
import time
import numpy as np
from typing import Tuple

from .base import ArmBase
import config


class RealArm(ArmBase):
    """
    真机机械臂控制
    现场根据实际 SDK 接口填充
    """

    def __init__(self, ip: str = None, port: int = None):
        self.ip = ip or config.REAL_ARM_IP
        self.port = port or config.REAL_ARM_PORT
        self._connected = False
        self._arm = None  # SDK 实例

    # ==================== 生命周期 ====================

    def connect(self) -> bool:
        """连接机械臂"""
        try:
            # TODO: 现场替换为实际 SDK 连接代码
            # 示例：
            # from high_robotic_sdk import ArmAPI
            # self._arm = ArmAPI(self.ip, self.port)
            # self._arm.connect()
            print(f"[RealArm] 连接机械臂 {self.ip}:{self.port}")
            self._connected = True
            return True
        except Exception as e:
            print(f"[RealArm] 连接失败: {e}")
            return False

    def disconnect(self) -> None:
        if self._arm:
            # TODO: 现场填断开连接代码
            # self._arm.disconnect()
            pass
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    # ==================== 关节控制 ====================

    def get_joint_angles(self) -> np.ndarray:
        """获取当前关节角度（度）"""
        # TODO: 现场填
        # return np.array(self._arm.get_joint_angles())
        return np.zeros(6)

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取末端位姿"""
        # TODO: 现场填
        # pos, ori = self._arm.get_ee_pose()
        # return np.array(pos), np.array(ori)
        return np.zeros(3), np.zeros(4)

    def move_joints(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """移动到指定关节角度，阻塞"""
        # TODO: 现场填
        # self._arm.movej(angles, speed=speed*50)  # 速度比例
        # self._arm.wait_move_done()
        return True

    def move_joints_async(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """异步移动"""
        # TODO: 现场填
        # self._arm.movej(angles, speed=speed*50)
        return True

    def is_moving(self) -> bool:
        # TODO: 现场填
        # return self._arm.is_moving()
        return False

    def wait_until_stop(self, timeout: float = 10.0) -> bool:
        # TODO: 现场填
        # start = time.time()
        # while self._arm.is_moving():
        #     if time.time() - start > timeout:
        #         return False
        #     time.sleep(0.05)
        return True

    # ==================== 笛卡尔控制 ====================

    def move_ee(self, pos: np.ndarray, ori=None, speed: float = 1.0) -> bool:
        """移动末端到指定位置"""
        # TODO: 现场填
        # self._arm.move_l(pos, ori, speed=speed*50)
        # self._arm.wait_move_done()
        return True

    # ==================== 夹爪 ====================

    def set_gripper(self, open_ratio: float) -> bool:
        """设置夹爪开合度 0=闭合, 1=打开"""
        # TODO: 现场填
        # self._arm.set_gripper(open_ratio)
        time.sleep(0.3)
        return True

    def get_gripper(self) -> float:
        # TODO: 现场填
        return 0.5

    # ==================== 工具 ====================

    def home(self) -> bool:
        """回零位"""
        # TODO: 现场填
        # self._arm.go_home()
        return True

    def stop(self) -> bool:
        """急停"""
        # TODO: 现场填
        # self._arm.stop()
        return True
