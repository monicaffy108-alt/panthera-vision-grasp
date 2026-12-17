"""
视觉检测模块
支持两种模式：
1. 仿真模式：从 MuJoCo 渲染相机画面，用 YOLO 检测
2. 真机模式：从 USB 摄像头采集画面，用 YOLO 检测
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO

import config


class ObjectDetector:
    """目标检测器"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path or config.YOLO_MODEL_PATH
        self.model = None
        self._camera = None
        self._sim_arm = None  # 仿真模式下的机械臂实例

    def load_model(self) -> bool:
        """加载 YOLO 模型"""
        try:
            self.model = YOLO(self.model_path)
            print(f"[Detector] 模型加载成功: {self.model_path}")
            return True
        except Exception as e:
            print(f"[Detector] 模型加载失败: {e}")
            return False

    # ========== 摄像头 ==========

    def open_camera(self, index: int = None) -> bool:
        """打开 USB 摄像头（真机模式）"""
        index = index if index is not None else config.CAMERA_INDEX
        try:
            self._camera = cv2.VideoCapture(index)
            self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            if self._camera.isOpened():
                print(f"[Detector] 摄像头 {index} 已打开")
                return True
            print(f"[Detector] 摄像头 {index} 打开失败")
            return False
        except Exception as e:
            print(f"[Detector] 摄像头错误: {e}")
            return False

    def close_camera(self):
        if self._camera:
            self._camera.release()
            self._camera = None

    def set_sim_arm(self, sim_arm):
        """设置仿真机械臂（用于从仿真渲染相机画面）"""
        self._sim_arm = sim_arm

    # ========== 图像获取 ==========

    def get_frame(self) -> Optional[np.ndarray]:
        """获取一帧图像"""
        if self._sim_arm and config.SIM_USE_RENDERED_CAMERA:
            # 仿真模式：从 MuJoCo 渲染
            try:
                return self._sim_arm.render_camera(
                    width=config.CAMERA_WIDTH,
                    height=config.CAMERA_HEIGHT
                )
            except Exception as e:
                print(f"[Detector] 渲染失败: {e}")
                return None
        elif self._camera:
            # 真机模式：从摄像头读
            ret, frame = self._camera.read()
            if ret:
                return frame
        return None

    # ========== 检测 ==========

    def detect(self, frame: np.ndarray = None) -> Tuple[Optional[np.ndarray], List[Dict]]:
        """
        检测目标
        返回: (带检测框的图像, 检测结果列表)
        每个检测结果: {class_id, class_name, conf, bbox: [x1,y1,x2,y2], center: [x,y]}
        """
        if frame is None:
            frame = self.get_frame()
        if frame is None or self.model is None:
            return frame, []

        # 运行检测
        results = self.model(frame, verbose=False)

        detections = []
        result_img = frame.copy()

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                conf = float(box.conf[0])

                if conf < 0.5:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                detections.append({
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2],
                    'center': [cx, cy],
                })

                # 画框
                color = self._get_color(cls_id)
                cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
                label = f"{cls_name} {conf:.2f}"
                cv2.putText(result_img, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return result_img, detections

    def detect_objects(self, frame: np.ndarray = None) -> List[Dict]:
        """只返回检测结果，不返回图像"""
        _, dets = self.detect(frame)
        return dets

    # ========== 像素坐标 → 世界坐标 ==========

    def pixel_to_world(self, px: int, py: int, frame_shape: Tuple[int, int]) -> Tuple[float, float]:
        """
        将像素坐标转换为机械臂基座坐标系下的 XY 坐标（米）
        简化版：假设相机是正俯视的，直接线性映射
        现场需要用手眼标定矩阵替换
        """
        h, w = frame_shape[:2]

        # 简化：假设相机正俯视桌面
        # 桌面范围：x [0.2, 0.7], y [-0.3, 0.3]
        # 像素范围：0~w, 0~h
        x = 0.2 + (px / w) * 0.5  # 0.2 ~ 0.7
        y = -0.3 + (py / h) * 0.6  # -0.3 ~ 0.3

        return x, y

    # ========== 工具 ==========

    def _get_color(self, cls_id: int) -> Tuple[int, int, int]:
        """根据类别 ID 生成颜色"""
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (255, 128, 0), (128, 0, 255), (0, 255, 128),
        ]
        return colors[cls_id % len(colors)]

    def release(self):
        self.close_camera()
