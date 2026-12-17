"""
YOLOv8 实时目标检测 Demo
用法：python 01_yolo_demo.py
按 q 退出
"""
import cv2
from ultralytics import YOLO

# 加载模型
model = YOLO('yolov8n.pt')

# 打开摄像头（0 是默认摄像头，有多个的话改数字）
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头！")
    print("如果是 Mac，可能需要在系统设置里允许终端访问摄像头")
    exit()

print("摄像头已打开，按 q 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取画面")
        break

    # YOLO 检测
    results = model(frame, verbose=False)

    # 画检测结果
    annotated_frame = results[0].plot()

    # 显示
    cv2.imshow('YOLOv8 Detection', annotated_frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
