"""
MuJoCo 仿真机械臂
封装成 ArmBase 接口，可以无缝替换成真机
"""
import os
import time
import threading
import numpy as np
import mujoco
import mujoco.viewer
from typing import Tuple

from .base import ArmBase
import config


class SimArm(ArmBase):
    """MuJoCo 仿真机械臂"""

    def __init__(self, scene_file: str = None, auto_start_viewer: bool = False):
        self.scene_file = scene_file or config.SIM_SCENE_FILE
        self.auto_start_viewer = auto_start_viewer

        self.model = None
        self.data = None
        self.viewer = None
        self._connected = False
        self._running = False

        # 目标角度（度）
        self._target_angles = np.zeros(6)
        self._target_grip = 0.5  # 0=合, 1=开

        # PD 增益
        self.kp = 0.35
        self.kd = 0.02

        # 线程锁
        self._lock = threading.Lock()
        self._sim_thread = None
        self._viewer_thread = None

        # 运动状态
        self._move_start_time = 0
        self._move_duration = 0
        self._move_start_angles = np.zeros(6)
        self._move_end_angles = np.zeros(6)
        self._is_moving = False

    # ==================== 生命周期 ====================

    def connect(self) -> bool:
        """加载模型，启动仿真"""
        try:
            # 读取场景文件
            with open(self.scene_file, 'r') as f:
                xml_str = f.read()

            self.model = mujoco.MjModel.from_xml_string(xml_str)
            self.data = mujoco.MjData(self.model)

            # 初始化位置（待命位）
            self._target_angles = np.array([0, -35, 25, 0, -80, 0], dtype=float)
            self._target_grip = 0.4

            # 跑几步稳定
            for _ in range(200):
                mujoco.mj_step(self.model, self.data)

            self._connected = True
            self._running = True

            # 启动仿真线程
            self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
            self._sim_thread.start()

            # 自动启动 viewer
            if self.auto_start_viewer:
                self.start_viewer()

            return True
        except Exception as e:
            print(f"[SimArm] 连接失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def disconnect(self) -> None:
        self._running = False
        if self.viewer:
            self.viewer.close()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    # ==================== Viewer ====================

    def start_viewer(self):
        """启动 MuJoCo viewer"""
        if self.viewer is not None:
            return

        def _viewer_thread():
            try:
                mujoco.viewer.launch(self.model, self.data)
            except Exception as e:
                print(f"[SimArm] Viewer 错误: {e}")

        self._viewer_thread = threading.Thread(target=_viewer_thread, daemon=True)
        self._viewer_thread.start()

    # ==================== 仿真循环 ====================

    def _sim_loop(self):
        """仿真主循环（后台线程）"""
        dt = self.model.opt.timestep
        while self._running:
            with self._lock:
                # PD 控制
                for i in range(6):
                    q = np.degrees(self.data.joint(f'J{i+1}').qpos[0])
                    qd = np.degrees(self.data.joint(f'J{i+1}').qvel[0])
                    err = self._target_angles[i] - q
                    err_d = -qd
                    ctrl = self.kp * err + self.kd * err_d
                    self.data.ctrl[i] = np.clip(ctrl, -3, 3)

                # 夹爪控制
                gL_target = np.interp(self._target_grip, [0, 1], [0, -25])
                gR_target = np.interp(self._target_grip, [0, 1], [0, 25])
                cL = np.degrees(self.data.joint('finger_L').qpos[0])
                cR = np.degrees(self.data.joint('finger_R').qpos[0])
                self.data.ctrl[6] = np.clip(0.25 * (gL_target - cL), -1, 1)
                self.data.ctrl[7] = np.clip(0.25 * (gR_target - cR), -1, 1)

                # 插值运动
                if self._is_moving:
                    elapsed = time.time() - self._move_start_time
                    t = min(elapsed / max(self._move_duration, 0.001), 1.0)
                    t_smooth = 0.5 - 0.5 * np.cos(t * np.pi)
                    self._target_angles = self._move_start_angles + t_smooth * (
                        self._move_end_angles - self._move_start_angles
                    )
                    if t >= 1.0:
                        self._is_moving = False

                # 步进仿真
                mujoco.mj_step(self.model, self.data)

            time.sleep(dt * 0.5)  # 留出时间给 viewer

    # ==================== 关节控制 ====================

    def get_joint_angles(self) -> np.ndarray:
        angles = np.zeros(6)
        with self._lock:
            for i in range(6):
                angles[i] = np.degrees(self.data.joint(f'J{i+1}').qpos[0])
        return angles

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取末端位置（从夹爪 body 取）"""
        with self._lock:
            pos = self.data.body('gripper').xpos.copy()
            # 简单返回位置，方向暂时用四元数
            ori = self.data.body('gripper').xquat.copy()
        return pos, ori

    def move_joints(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """阻塞移动"""
        self.move_joints_async(angles, speed)
        return self.wait_until_stop(timeout=10.0)

    def move_joints_async(self, angles: np.ndarray, speed: float = 1.0) -> bool:
        """异步移动"""
        with self._lock:
            self._move_start_angles = self._target_angles.copy()
            self._move_end_angles = np.array(angles, dtype=float).copy()
            self._move_start_time = time.time()
            # 估算时间：角度差越大，时间越长
            max_diff = np.max(np.abs(self._move_end_angles - self._move_start_angles))
            self._move_duration = max(max_diff / 60.0 / speed, 0.5)
            self._is_moving = True
        return True

    def is_moving(self) -> bool:
        return self._is_moving

    def wait_until_stop(self, timeout: float = 10.0) -> bool:
        start = time.time()
        while self._is_moving:
            if time.time() - start > timeout:
                return False
            time.sleep(0.02)
        return True

    # ==================== 笛卡尔控制 ====================

    def move_ee(self, pos: np.ndarray, ori=None, speed: float = 1.0) -> bool:
        """
        移动末端到指定位置（米）
        用预置点插值实现简单 IK
        """
        x, y = pos[0], pos[1]
        z = pos[2] if len(pos) > 2 else config.GRASP_APPROACH_HEIGHT

        # 找最近的两个预置点插值
        angles = self._interp_preset(x, y)
        if angles is None:
            print(f"[SimArm] 位置 ({x:.3f}, {y:.3f}) 超出工作范围")
            return False

        # 简单调整 J3 来匹配高度（粗略近似，够用）
        # 高度越高，J3 越大（手臂越直）
        base_z = 0.15  # 基准高度
        z_diff = z - base_z
        angles[2] += z_diff * 80  # 粗略比例

        return self.move_joints(angles, speed)

    def _interp_preset(self, x: float, y: float) -> np.ndarray:
        """从预置抓取点插值得到关节角度"""
        points = config.PRESET_GRASP_POINTS
        if not points:
            return None

        # 找最近的两个点
        dists = []
        for i, (px, py, _) in enumerate(points):
            d = np.sqrt((x - px)**2 + (y - py)**2)
            dists.append((d, i))
        dists.sort()

        if len(dists) < 2 or dists[0][0] < 0.001:
            return np.array(points[dists[0][1]][2], dtype=float)

        # 两点线性插值
        d1, i1 = dists[0]
        d2, i2 = dists[1]
        total = d1 + d2
        if total < 0.001:
            return np.array(points[i1][2], dtype=float)

        w1 = d2 / total
        w2 = d1 / total
        a1 = np.array(points[i1][2], dtype=float)
        a2 = np.array(points[i2][2], dtype=float)
        return w1 * a1 + w2 * a2

    # ==================== 夹爪 ====================

    def set_gripper(self, open_ratio: float) -> bool:
        with self._lock:
            self._target_grip = np.clip(open_ratio, 0, 1)
        # 等一下让夹爪动到位
        time.sleep(0.3)
        return True

    def get_gripper(self) -> float:
        with self._lock:
            return self._target_grip

    # ==================== 工具 ====================

    def home(self) -> bool:
        home_angles = np.array([0, -35, 25, 0, -80, 0], dtype=float)
        return self.move_joints(home_angles, speed=0.8)

    def stop(self) -> bool:
        with self._lock:
            self._is_moving = False
            # 保持当前角度
            for i in range(6):
                self._target_angles[i] = np.degrees(self.data.joint(f'J{i+1}').qpos[0])
        return True

    # ==================== 额外：渲染相机画面 ====================

    def render_camera(self, width: int = 640, height: int = 480) -> np.ndarray:
        """
        从仿真相机渲染一帧图像（模拟摄像头画面）
        返回 BGR 格式图像，和 OpenCV 一致
        """
        with self._lock:
            renderer = mujoco.Renderer(self.model, height=height, width=width)
            renderer.update_scene(self.data, camera="top_cam")
            img = renderer.render()
            renderer.close()
        # MuJoCo 返回 RGB，转 BGR
        return img[:, :, ::-1].copy()
