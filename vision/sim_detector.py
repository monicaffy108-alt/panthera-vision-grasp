"""
模拟检测模块（仿真用）
直接从仿真场景中读取物体位置，模拟 YOLO 检测结果
这样 Web 界面上就能看到检测框了
"""
import numpy as np
import cv2
from typing import List, Dict, Tuple


class SimDetector:
    """仿真检测器：从 MuJoCo 场景读取物体位置，生成模拟检测结果"""

    # 预定义物体信息
    OBJECT_INFO = {
        'cup_blue':      {'class_name': 'cup',      'color': (30, 100, 255), 'size': (0.06, 0.12)},
        'block_red':     {'class_name': 'block',    'color': (50, 50, 230),  'size': (0.06, 0.06)},
        'block_green':   {'class_name': 'block',    'color': (50, 200, 80),  'size': (0.06, 0.06)},
        'ball_orange':   {'class_name': 'ball',     'color': (40, 140, 255), 'size': (0.05, 0.05)},
        'bottle_purple': {'class_name': 'bottle',   'color': (160, 80, 180), 'size': (0.05, 0.13)},
    }

    def __init__(self, sim_arm):
        self.sim_arm = sim_arm
        self._model = sim_arm.model
        self._data = sim_arm.data

    def detect(self, frame: np.ndarray = None) -> Tuple[np.ndarray, List[Dict]]:
        """
        模拟检测：从仿真中获取物体位置，计算像素坐标，画检测框
        返回 (带框的图像, 检测结果列表)
        """
        if frame is None:
            frame = self.sim_arm.render_camera()
        if frame is None:
            return None, []

        h, w = frame.shape[:2]
        result_img = frame.copy()
        detections = []

        # 从仿真相机获取投影矩阵
        import mujoco
        renderer = mujoco.Renderer(self._model, height=h, width=w)
        renderer.update_scene(self._data, camera="top_cam")

        # 获取相机参数
        cam = self._model.camera('top_cam')

        for body_name, info in self.OBJECT_INFO.items():
            try:
                # 获取物体在世界坐标系中的位置
                body_pos = self._data.body(body_name).xpos
            except:
                continue

            # 将 3D 坐标投影到 2D 像素坐标
            px, py = self._project_to_pixel(body_pos, w, h)
            if px < 0 or px > w or py < 0 or py > h:
                continue

            # 估计检测框大小（根据物体尺寸和距离粗略估计）
            obj_w, obj_h = info['size']
            # 简化：按比例估算像素大小
            scale = w / 0.8  # 假设相机视野约 0.8m 宽
            box_w = int(obj_w * scale)
            box_h = int(obj_h * scale)

            x1 = int(px - box_w / 2)
            y1 = int(py - box_h / 2)
            x2 = int(px + box_w / 2)
            y2 = int(py + box_h / 2)

            # 置信度（加一点随机波动，更真实）
            conf = 0.85 + np.random.uniform(-0.08, 0.08)
            conf = min(max(conf, 0.7), 0.98)

            detections.append({
                'class_name': info['class_name'],
                'class_id': list(self.OBJECT_INFO.keys()).index(body_name),
                'confidence': conf,
                'bbox': [x1, y1, x2, y2],
                'center': [int(px), int(py)],
                'body_name': body_name,
                'world_pos': body_pos.tolist(),
            })

            # 画检测框
            color = info['color']
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            label = f"{info['class_name']} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(result_img, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
            cv2.putText(result_img, label, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        renderer.close()
        return result_img, detections

    def _project_to_pixel(self, pos, w, h):
        """
        简化的 3D→2D 投影
        假设相机正俯视桌面，位于 (0.45, 0, 0.6)
        """
        # 相机位置（和 scene.xml 里的 top_cam 对应）
        cam_x, cam_y, cam_z = 0.45, 0.0, 0.6

        # 简化正射投影：相机向下看，XY 直接映射
        # 视野范围（估计）
        view_w = 0.8  # 水平视野 0.8m
        view_h = 0.6  # 垂直视野 0.6m

        # 物体相对于相机中心的偏移
        dx = pos[0] - cam_x
        dy = pos[1] - cam_y

        # 转换为像素（注意：图像 Y 轴是反的）
        px = w / 2 + dx / view_w * w
        py = h / 2 + dy / view_h * h  # 注意：这里如果相机朝下，y 方向可能要取反

        return px, py

    def get_objects_world(self) -> List[Dict]:
        """获取所有物体的世界坐标"""
        objects = []
        for body_name, info in self.OBJECT_INFO.items():
            try:
                pos = self._data.body(body_name).xpos
                objects.append({
                    'name': body_name,
                    'class_name': info['class_name'],
                    'pos': pos.tolist(),
                })
            except:
                pass
        return objects
