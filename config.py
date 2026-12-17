"""
全局配置
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== 机械臂配置 ==========
# 模式: 'sim' (仿真) 或 'real' (真机)
ARM_MODE = 'sim'

# 真机串口/IP 配置（现场填）
REAL_ARM_IP = '192.168.1.100'
REAL_ARM_PORT = 8080

# 仿真场景文件
SIM_SCENE_FILE = os.path.join(BASE_DIR, 'data', 'scene.xml')

# ========== 视觉配置 ==========
# YOLO 模型路径
YOLO_MODEL_PATH = os.path.join(BASE_DIR, 'yolov8n.pt')

# 摄像头配置
CAMERA_INDEX = 0  # USB 摄像头索引
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# 仿真模式下是否用 MuJoCo 渲染的相机画面
SIM_USE_RENDERED_CAMERA = True

# ========== 手眼标定参数（现场标定后填）==========
# 相机坐标系 → 机械臂基座坐标系 的变换矩阵
# 4x4 齐次变换矩阵，单位：米
HAND_EYE_MATRIX = [
    [1, 0, 0, 0.5],
    [0, 1, 0, 0.0],
    [0, 0, 1, 0.3],
    [0, 0, 0, 1.0],
]

# ========== 抓取配置 ==========
# 桌面高度（机械臂基座坐标系）
TABLE_HEIGHT = 0.04

# 抓取时夹爪上方安全高度
GRASP_APPROACH_HEIGHT = 0.12

# 放置区坐标
DROP_ZONE_X = 0.3
DROP_ZONE_Y = -0.2
DROP_ZONE_Z = 0.06

# 预置抓取点（桌面不同位置的关节角度，用于插值）
# 格式: (x, y, [J1, J2, J3, J4, J5, J6])
PRESET_GRASP_POINTS = [
    (0.45, -0.15, [-20, 30, 55, 0, 85, 0]),
    (0.45,  0.0,  [-10, 32, 58, 0, 88, 0]),
    (0.45,  0.15, [  0, 35, 60, 0, 90, 0]),
    (0.55, -0.15, [-25, 25, 50, 0, 80, 0]),
    (0.55,  0.0,  [-15, 28, 53, 0, 83, 0]),
    (0.55,  0.15, [ -5, 30, 55, 0, 85, 0]),
]

# ========== Web GUI 配置 ==========
WEB_SERVER_HOST = '0.0.0.0'
WEB_SERVER_PORT = 8000

# ========== 调试配置 ==========
DEBUG = True
LOG_LEVEL = 'INFO'
