"""
抓取规划模块
负责：
1. 从检测结果中选择目标物体
2. 规划抓取位置
3. 执行完整抓取流程
"""
import time
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum

from arm.base import ArmBase
from vision.detector import ObjectDetector
import config


class GraspState(Enum):
    IDLE = 'idle'
    DETECTING = 'detecting'
    APPROACHING = 'approaching'
    GRASPING = 'grasping'
    LIFTING = 'lifting'
    MOVING = 'moving'
    PLACING = 'placing'
    DONE = 'done'
    FAILED = 'failed'


class GraspPlanner:
    """抓取规划器"""

    def __init__(self, arm: ArmBase, detector: ObjectDetector):
        self.arm = arm
        self.detector = detector
        self.state = GraspState.IDLE
        self.current_target = None
        self.grab_history = []

    # ========== 目标选择 ==========

    def find_object_by_name(self, name: str) -> Optional[Dict]:
        """根据名称找物体（模糊匹配）"""
        frame, detections = self.detector.detect()
        if not detections:
            return None

        name_lower = name.lower()
        for det in detections:
            if name_lower in det['class_name'].lower():
                det['frame_shape'] = frame.shape[:2] if frame is not None else (480, 640)
                return det

        # 没找到完全匹配的，返回置信度最高的
        if detections:
            best = max(detections, key=lambda d: d['confidence'])
            best['frame_shape'] = frame.shape[:2] if frame is not None else (480, 640)
            return best
        return None

    def get_all_objects(self) -> List[Dict]:
        """获取所有检测到的物体"""
        frame, detections = self.detector.detect()
        for det in detections:
            det['frame_shape'] = frame.shape[:2] if frame is not None else (480, 640)
        return detections

    def get_object_world_pos(self, det: Dict) -> Tuple[float, float]:
        """获取物体在机械臂坐标系下的 XY 坐标"""
        px, py = det['center']
        frame_shape = det.get('frame_shape', (480, 640))
        return self.detector.pixel_to_world(px, py, frame_shape)

    # ========== 单物体抓取 ==========

    def grasp_object(self, target_name: str = None, target_det: Dict = None) -> bool:
        """
        抓取指定物体
        target_name: 物体名称（模糊匹配）
        target_det: 直接传检测结果（可选）
        """
        print(f"\n[Planner] 开始抓取: {target_name or '自动选择'}")
        self.state = GraspState.DETECTING

        # 1. 找到目标
        if target_det is None:
            if target_name:
                det = self.find_object_by_name(target_name)
            else:
                objs = self.get_all_objects()
                det = objs[0] if objs else None

            if det is None:
                print("[Planner] ❌ 未找到目标物体")
                self.state = GraspState.FAILED
                return False
        else:
            det = target_det

        self.current_target = det
        obj_x, obj_y = self.get_object_world_pos(det)
        print(f"[Planner] 目标位置: ({obj_x:.3f}, {obj_y:.3f})m  "
              f"类别: {det['class_name']}  置信度: {det['confidence']:.2f}")

        # 2. 移动到物体上方
        self.state = GraspState.APPROACHING
        print("[Planner] 移动到物体上方...")
        approach_pos = np.array([obj_x, obj_y, config.GRASP_APPROACH_HEIGHT])
        if not self.arm.move_ee(approach_pos, speed=0.6):
            print("[Planner] ❌ 移动失败")
            self.state = GraspState.FAILED
            return False

        # 3. 打开夹爪
        print("[Planner] 打开夹爪")
        self.arm.set_gripper(1.0)
        time.sleep(0.3)

        # 4. 下降抓取
        self.state = GraspState.GRASPING
        print("[Planner] 下降抓取...")
        grasp_pos = np.array([obj_x, obj_y, config.TABLE_HEIGHT + 0.06])
        if not self.arm.move_ee(grasp_pos, speed=0.4):
            print("[Planner] ❌ 下降失败")
            self.state = GraspState.FAILED
            return False
        time.sleep(0.2)

        # 5. 闭合夹爪
        print("[Planner] 闭合夹爪")
        self.arm.set_gripper(0.1)  # 不完全闭合，留点力
        time.sleep(0.5)

        # 6. 抬起
        self.state = GraspState.LIFTING
        print("[Planner] 抬起物体...")
        lift_pos = np.array([obj_x, obj_y, config.GRASP_APPROACH_HEIGHT + 0.05])
        if not self.arm.move_ee(lift_pos, speed=0.5):
            print("[Planner] ❌ 抬起失败")
            self.state = GraspState.FAILED
            return False

        print("[Planner] ✅ 抓取成功!")
        self.state = GraspState.DONE
        self.grab_history.append(det['class_name'])
        return True

    # ========== 抓取 + 放置 ==========

    def grasp_and_place(self, target_name: str = None,
                        place_pos: np.ndarray = None) -> bool:
        """抓取物体并放到指定位置"""
        if place_pos is None:
            place_pos = np.array([config.DROP_ZONE_X, config.DROP_ZONE_Y, config.DROP_ZONE_Z])

        # 先抓取
        if not self.grasp_object(target_name):
            return False

        # 移动到放置区
        self.state = GraspState.MOVING
        print(f"[Planner] 移动到放置区 ({place_pos[0]:.2f}, {place_pos[1]:.2f})...")

        # 先抬高再移动（避免碰到其他物体）
        high_pos = np.array([place_pos[0], place_pos[1], config.GRASP_APPROACH_HEIGHT + 0.05])
        if not self.arm.move_ee(high_pos, speed=0.6):
            print("[Planner] ❌ 移动失败")
            self.state = GraspState.FAILED
            return False

        # 下降
        self.state = GraspState.PLACING
        print("[Planner] 下降放置...")
        place_down = np.array([place_pos[0], place_pos[1], config.TABLE_HEIGHT + 0.06])
        if not self.arm.move_ee(place_down, speed=0.4):
            print("[Planner] ❌ 下降失败")
            self.state = GraspState.FAILED
            return False
        time.sleep(0.2)

        # 释放
        print("[Planner] 释放物体")
        self.arm.set_gripper(1.0)
        time.sleep(0.4)

        # 抬起
        lift_pos = np.array([place_pos[0], place_pos[1], config.GRASP_APPROACH_HEIGHT])
        self.arm.move_ee(lift_pos, speed=0.5)

        # 回家
        self.arm.home()

        print("[Planner] ✅ 抓取+放置完成!")
        self.state = GraspState.IDLE
        return True

    # ========== 分拣 ==========

    def sort_objects(self, rules: Dict[str, Tuple[float, float]] = None) -> int:
        """
        分拣物体
        rules: {类别名: (放置区x, 放置区y)}
        返回成功抓取的数量
        """
        if rules is None:
            # 默认规则：左边放杯子类，右边放球类
            rules = {
                'cup': (0.2, -0.15),
                'bottle': (0.2, 0.0),
                'sports ball': (0.2, 0.15),
            }

        success_count = 0
        max_attempts = 10

        for _ in range(max_attempts):
            objs = self.get_all_objects()
            if not objs:
                print("[Planner] 没有更多物体了")
                break

            # 取置信度最高的
            det = max(objs, key=lambda d: d['confidence'])
            cls_name = det['class_name']

            # 找匹配的放置规则
            place_xy = None
            for rule_name, xy in rules.items():
                if rule_name.lower() in cls_name.lower():
                    place_xy = xy
                    break

            if place_xy is None:
                # 没匹配到规则，放默认位置
                place_xy = (config.DROP_ZONE_X, config.DROP_ZONE_Y)

            place_pos = np.array([place_xy[0], place_xy[1], config.DROP_ZONE_Z])

            print(f"\n[Planner] 分拣: {cls_name} → ({place_xy[0]:.2f}, {place_xy[1]:.2f})")

            if self.grasp_and_place(target_det=det, place_pos=place_pos):
                success_count += 1
            else:
                print(f"[Planner] ⚠️  抓取 {cls_name} 失败，跳过")
                # 跳过这个，下一个
                time.sleep(0.5)

        print(f"\n[Planner] 分拣完成，成功 {success_count} 个")
        return success_count

    # ========== 状态查询 ==========

    def get_state(self) -> str:
        return self.state.value

    def is_busy(self) -> bool:
        return self.state not in (GraspState.IDLE, GraspState.DONE, GraspState.FAILED)
