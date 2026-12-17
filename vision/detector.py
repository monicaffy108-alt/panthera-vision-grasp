"""
视觉检测模块
基于 YOLOv8 的目标检测 + 颜色识别
"""
import cv2
import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    """目标检测器"""
    
    # 常见颜色的 HSV 范围
    COLOR_RANGES = {
        'red': [
            (np.array([0, 100, 100]), np.array([10, 255, 255])),
            (np.array([160, 100, 100]), np.array([180, 255, 255]))
        ],
        'blue': [
            (np.array([100, 100, 100]), np.array([130, 255, 255]))
        ],
        'green': [
            (np.array([40, 50, 50]), np.array([80, 255, 255]))
        ],
        'orange': [
            (np.array([10, 100, 100]), np.array([25, 255, 255]))
        ],
        'yellow': [
            (np.array([25, 100, 100]), np.array([40, 255, 255]))
        ],
    }
    
    def __init__(self, model_path='yolov8n.pt'):
        print(f"加载 YOLO 模型: {model_path}")
        self.model = YOLO(model_path)
        print("✅ 模型加载完成")
    
    def detect(self, frame, conf_threshold=0.5):
        """
        检测图像中的物体
        返回: list of dict {class_name, confidence, bbox, center, color}
        """
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < conf_threshold:
                    continue
                
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 中心点
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # 检测主要颜色
                color = self._detect_color(frame, int(x1), int(y1), int(x2), int(y2))
                
                detections.append({
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'center': [cx, cy],
                    'color': color
                })
        
        return detections
    
    def _detect_color(self, frame, x1, y1, x2, y2):
        """检测物体的主要颜色"""
        # 取物体中心区域
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        w, h = (x2 - x1) // 3, (y2 - y1) // 3
        
        roi = frame[max(0, cy-h):min(frame.shape[0], cy+h),
                    max(0, cx-w):min(frame.shape[1], cx+w)]
        
        if roi.size == 0:
            return 'unknown'
        
        # 转 HSV
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        max_pixels = 0
        best_color = 'unknown'
        
        for color_name, ranges in self.COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                mask += cv2.inRange(hsv, lower, upper)
            
            pixel_count = cv2.countNonZero(mask)
            if pixel_count > max_pixels:
                max_pixels = pixel_count
                best_color = color_name
        
        # 至少 30% 像素匹配才认为是这个颜色
        total_pixels = roi.shape[0] * roi.shape[1]
        if max_pixels < total_pixels * 0.3:
            return 'unknown'
        
        return best_color
    
    def find_object(self, detections, class_name=None, color=None):
        """
        根据类别和颜色找目标物体
        返回置信度最高的匹配物体
        """
        candidates = detections
        
        if class_name:
            candidates = [d for d in candidates if d['class_name'].lower() == class_name.lower()]
        
        if color and color != 'any':
            candidates = [d for d in candidates if d['color'] == color.lower()]
        
        if not candidates:
            return None
        
        return max(candidates, key=lambda x: x['confidence'])
    
    def draw_detections(self, frame, detections, target=None):
        """在图像上画出检测结果"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            is_target = (target is not None and 
                        det['class_name'] == target.get('class_name') and
                        det['center'] == target.get('center'))
            
            color = (244, 114, 182) if is_target else (74, 222, 128)  # 粉色/绿色
            thickness = 3 if is_target else 2
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            label = f"{det['class_name']} {det['confidence']:.0%}"
            if det['color'] != 'unknown':
                label += f" [{det['color']}]"
            
            # 标签背景
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame


# ========== 测试 ==========
if __name__ == "__main__":
    print("测试 YOLO 检测...")
    detector = ObjectDetector('yolov8n.pt')
    
    # 用一张假图测试
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dets = detector.detect(test_img)
    print(f"检测到 {len(dets)} 个物体（假图，正常为 0）")
    print("✅ 视觉检测模块正常")
