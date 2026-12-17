"""
视觉引导机械臂抓取系统 - 主程序
================================
整合 YOLO 目标检测 + 手眼标定 + 机械臂控制

流程：
1. 摄像头采集画面
2. YOLO 检测目标物体
3. 通过手眼标定结果把像素坐标转成机械臂坐标系
4. 控制机械臂抓取
5. 放到指定位置

使用前需要：
- 完成手眼标定（运行 02_hand_eye_calibration.py）
- 连接机械臂
- 连接摄像头
"""
import cv2
import numpy as np
from ultralytics import YOLO

# 导入机械臂控制器（实际使用时取消注释）
# from arm_controller import ArmController


class VisionGraspSystem:
    """视觉抓取系统"""

    def __init__(self, model_path='yolov8n.pt', calib_path='hand_eye_result.npz'):
        # 加载 YOLO 模型
        print("加载 YOLO 模型...")
        self.model = YOLO(model_path)
        print("✅ 模型加载完成")

        # 加载手眼标定结果
        self.T_cam2base = None
        self.camera_matrix = None
        self.dist_coeffs = None
        self._load_calibration(calib_path)

        # 机械臂控制器（后面连接）
        self.arm = None

        # 摄像头
        self.cap = None

        # 目标物体类别（YOLO 里的类别名）
        self.target_class = "cup"  # 默认抓杯子，可以改

        # 桌面高度（机械臂坐标系，单位 mm）
        self.table_height = 50  # 需要实际测量调整

    def _load_calibration(self, calib_path):
        """加载手眼标定结果"""
        try:
            data = np.load(calib_path)
            self.T_cam2base = data['T_cam2base']
            self.camera_matrix = data['camera_matrix']
            self.dist_coeffs = data['dist_coeffs']
            print(f"✅ 手眼标定结果已加载")
        except FileNotFoundError:
            print(f"⚠️  未找到标定文件 {calib_path}，请先运行手眼标定")
            print("   暂时使用单位矩阵（视觉坐标=机械臂坐标，仅测试用）")
            self.T_cam2base = np.eye(4)
            self.camera_matrix = np.array([
                [500, 0, 320],
                [0, 500, 240],
                [0, 0, 1]
            ], dtype=np.float64)
            self.dist_coeffs = np.zeros(5)

    def connect_camera(self, camera_id=0):
        """连接摄像头"""
        print(f"连接摄像头 {camera_id}...")
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            print("❌ 无法打开摄像头")
            return False
        print("✅ 摄像头已连接")
        return True

    def connect_arm(self, ip="192.168.1.100"):
        """连接机械臂"""
        print(f"连接机械臂 {ip}...")
        # self.arm = ArmController(ip)
        # self.arm.connect()
        # self.arm.enable()
        print("⚠️  机械臂连接为模板代码，请实际连接后取消注释")
        return True

    def detect_objects(self, frame):
        """
        检测画面中的物体
        返回：检测结果列表，每个元素是 {class_name, conf, bbox, center_px}
        """
        results = self.model(frame, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                # 中心点像素坐标
                cx_px = (x1 + x2) / 2
                cy_px = (y1 + y2) / 2

                detections.append({
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2],
                    'center_px': [cx_px, cy_px]
                })

        return detections

    def pixel_to_robot(self, u, v, z_world=0):
        """
        把像素坐标转成机械臂基座坐标系下的 3D 坐标
        u, v: 像素坐标
        z_world: 物体在机械臂坐标系下的 z 值（桌面高度，已知）
        返回：[x, y, z] 机械臂基座坐标系下的坐标（mm）
        """
        # 1. 像素坐标 -> 相机坐标系下的射线方向
        # 用相机内参反投影
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]

        # 归一化图像坐标
        x_norm = (u - cx) / fx
        y_norm = (v - cy) / fy

        # 2. 已知 z_world，反求相机坐标系下的 3D 点
        # 这里假设桌面是平的，z = z_world（机械臂坐标系下）
        # 需要用手眼标定的变换矩阵
        # P_base = T_cam2base * P_cam

        # 简单近似：假设光轴垂直于桌面，直接比例缩放
        # 实际应用中需要更精确的计算
        # 这里用简化版：假设 z 已知，反推 x, y

        # 更准确的做法：
        # 1. 先把像素变成相机坐标系下的方向向量
        # 2. 用 T_cam2base 转到基座坐标系
        # 3. 用平面约束（z = table_height）求交点

        # 简化版本（需要实际标定后调参数）
        scale = 1.0  # 像素到 mm 的比例，需要实际校准
        x_cam = x_norm * 100  # 假设距离 100mm，占位值
        y_cam = y_norm * 100
        z_cam = 100

        P_cam = np.array([x_cam, y_cam, z_cam, 1])
        P_base = self.T_cam2base @ P_cam

        return P_base[:3]

    def find_target_object(self, detections, target_class=None):
        """
        从检测结果中找到目标物体
        默认找置信度最高的目标类别物体
        """
        if target_class:
            self.target_class = target_class

        # 过滤出目标类别的物体
        target_objects = [
            d for d in detections
            if d['class_name'] == self.target_class
        ]

        if not target_objects:
            return None

        # 找置信度最高的
        best = max(target_objects, key=lambda x: x['confidence'])
        return best

    def grasp_object(self, target_class=None):
        """
        执行一次完整的抓取流程
        """
        if not self.cap:
            print("❌ 摄像头未连接")
            return False

        # 1. 拍一张照
        ret, frame = self.cap.read()
        if not ret:
            print("❌ 无法读取画面")
            return False

        # 2. 检测物体
        detections = self.detect_objects(frame)
        print(f"检测到 {len(detections)} 个物体")

        # 3. 找到目标物体
        target = self.find_target_object(detections, target_class)
        if not target:
            print(f"❌ 未找到目标物体: {self.target_class}")
            return False

        print(f"找到目标: {target['class_name']} (置信度: {target['confidence']:.2f})")
        print(f"像素位置: ({target['center_px'][0]:.1f}, {target['center_px'][1]:.1f})")

        # 4. 像素坐标转机械臂坐标
        u, v = target['center_px']
        x, y, z = self.pixel_to_robot(u, v, self.table_height)
        print(f"机械臂坐标: x={x:.1f}, y={y:.1f}, z={z:.1f}")

        # 5. 机械臂抓取
        if self.arm:
            # 放置位置（右边 100mm）
            place_x = x
            place_y = y + 100
            place_z = z

            self.arm.pick_and_place(
                pick_x=x, pick_y=y, pick_z=z,
                place_x=place_x, place_y=place_y, place_z=place_z
            )
            print("✅ 抓取完成！")
        else:
            print("⚠️  机械臂未连接，跳过抓取动作")

        return True

    def run_live_view(self):
        """
        实时显示检测画面，按 g 抓取当前目标
        """
        if not self.cap:
            print("❌ 摄像头未连接")
            return

        print("实时检测模式")
        print("  按 g - 抓取当前目标")
        print("  按 c - 切换目标类别")
        print("  按 q - 退出")

        classes = list(self.model.names.values())
        class_idx = 41  # 默认 cup

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 检测
            results = self.model(frame, verbose=False)
            annotated = results[0].plot()

            # 显示提示
            cv2.putText(annotated, f"Target: {classes[class_idx]}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(annotated, "g:grasp | c:change target | q:quit",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Vision Grasp System', annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('g'):
                # 执行抓取
                self.target_class = classes[class_idx]
                self.grasp_object()
            elif key == ord('c'):
                # 切换目标类别
                class_idx = (class_idx + 1) % len(classes)
                print(f"目标切换为: {classes[class_idx]}")

        self.cap.release()
        cv2.destroyAllWindows()


# ==================== 主程序 ====================
if __name__ == "__main__":
    system = VisionGraspSystem()

    # 连接摄像头
    if not system.connect_camera(0):
        exit(1)

    # 连接机械臂（实际使用时取消注释）
    # system.connect_arm()

    # 启动实时视图
    system.run_live_view()
