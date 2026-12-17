"""
机械臂控制抽象基类
仿真版和真机版都继承这个接口
"""
from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np


class ArmBase(ABC):
    """机械臂控制接口"""

    # ---- 基础信息 ----
    @abstractmethod
    def get_joint_angles(self) -> np.ndarray:
        """获取当前关节角度（度）"""
        pass

    @abstractmethod
    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取末端位姿 (position [x,y,z], orientation)"""
        pass

    # ---- 关节空间控制 ----
    @abstractmethod
    def move_joints(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """移动到指定关节角度（度），阻塞直到到达"""
        pass

    @abstractmethod
    def move_joints_async(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """异步移动到指定关节角度"""
        pass

    @abstractmethod
    def is_moving(self) -> bool:
        """是否正在运动"""
        pass

    @abstractmethod
    def wait_until_stop(self, timeout: float = 10.0) -> bool:
        """等待运动停止"""
        pass

    # ---- 笛卡尔空间控制 ----
    @abstractmethod
    def move_ee(self, pos: np.ndarray, ori=None, speed: float = 1.0) -> bool:
        """移动末端到指定位置（米），阻塞直到到达"""
        pass

    # ---- 夹爪控制 ----
    @abstractmethod
    def set_gripper(self, open_ratio: float) -> bool:
        """设置夹爪开合度 0=闭合, 1=完全打开"""
        pass

    @abstractmethod
    def get_gripper(self) -> float:
        """获取当前夹爪开合度"""
        pass

    # ---- 工具方法 ----
    @abstractmethod
    def home(self) -> bool:
        """回零位/待命位"""
        pass

    @abstractmethod
    def stop(self) -> bool:
        """急停"""
        pass

    # ---- 生命周期 ----
    @abstractmethod
    def connect(self) -> bool:
        """连接机械臂"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接"""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """是否已连接"""
        pass
