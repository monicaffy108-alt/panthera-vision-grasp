"""
Panthera Vision Grasp - 主程序
视觉引导六轴机械臂抓取系统

使用方法:
  python main.py                  # 默认模式（配置文件中的 ARM_MODE）
  python main.py --mode sim       # 仿真模式
  python main.py --mode real      # 真机模式
  python main.py --no-viewer      # 不启动 MuJoCo viewer
  python main.py --port 5500      # 指定 Web 端口
  python main.py --sim-detect     # 使用模拟检测（仿真模式下显示检测框）
"""
import os
import sys
import time
import cv2
import base64
import argparse
import numpy as np

# 确保能 import 项目内模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from arm.sim_arm import SimArm
from arm.real_arm import RealArm
from vision.detector import ObjectDetector
from vision.sim_detector import SimDetector
from planner.grasp_planner import GraspPlanner
from gui.server import WebGUI


def parse_args():
    parser = argparse.ArgumentParser(description='Panthera Vision Grasp')
    parser.add_argument('--mode', type=str, default=None,
                        choices=['sim', 'real'], help='运行模式: sim 或 real')
    parser.add_argument('--no-viewer', action='store_true',
                        help='不启动 MuJoCo viewer（仿真模式下）')
    parser.add_argument('--port', type=int, default=None,
                        help='Web 服务器端口')
    parser.add_argument('--no-web', action='store_true',
                        help='不启动 Web GUI')
    parser.add_argument('--sim-detect', action='store_true',
                        help='使用模拟检测（仿真模式下直接从场景读物体位置）')
    return parser.parse_args()


def create_arm(mode: str, start_viewer: bool = True):
    """创建机械臂实例"""
    if mode == 'sim':
        print("🤖 初始化仿真机械臂...")
        arm = SimArm(auto_start_viewer=start_viewer)
    else:
        print("🦾 初始化真机机械臂...")
        arm = RealArm()

    if not arm.connect():
        print("❌ 机械臂连接失败!")
        sys.exit(1)

    print("✅ 机械臂连接成功")
    return arm


def create_detector(arm=None, use_sim_detect: bool = False):
    """创建检测器"""
    if use_sim_detect and config.ARM_MODE == 'sim':
        print("🎯 使用模拟检测模式（从仿真场景读取物体）...")
        sim_det = SimDetector(arm)
        # 测试一帧
        frame, dets = sim_det.detect()
        print(f"✅ 模拟检测就绪，检测到 {len(dets)} 个物体")
        return sim_det, True

    print("👁️  加载目标检测模型...")
    detector = ObjectDetector()

    if not detector.load_model():
        print("❌ 模型加载失败!")
        sys.exit(1)

    # 仿真模式下，用机械臂渲染相机
    if config.ARM_MODE == 'sim' and arm:
        detector.set_sim_arm(arm)
        print("✅ 仿真相机模式")
    else:
        # 真机模式下，打开 USB 摄像头
        if not detector.open_camera():
            print("⚠️  摄像头打开失败")

    return detector, False


def encode_frame_b64(frame: np.ndarray) -> str:
    """将图像编码为 base64 JPEG"""
    if frame is None:
        return ''
    _, enc = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(enc.tobytes()).decode()


def main():
    args = parse_args()

    # 覆盖配置
    if args.mode:
        config.ARM_MODE = args.mode
    if args.port:
        config.WEB_SERVER_PORT = args.port

    print("=" * 60)
    print("🦾 Panthera Vision Grasp")
    print("    视觉引导六轴机械臂抓取系统")
    print("=" * 60)
    mode_str = '仿真 (MuJoCo)' if config.ARM_MODE == 'sim' else '真机 (Panthera-HT)'
    detect_str = '模拟检测' if args.sim_detect else 'YOLO 检测'
    print(f"模式: {mode_str}")
    print(f"检测: {detect_str}")
    print(f"Web GUI: http://127.0.0.1:{config.WEB_SERVER_PORT}")
    print("=" * 60)
    print()

    # 1. 创建机械臂
    start_viewer = not args.no_viewer and config.ARM_MODE == 'sim'
    arm = create_arm(config.ARM_MODE, start_viewer=start_viewer)

    # 2. 创建检测器
    detector, is_sim_detector = create_detector(arm, use_sim_detect=args.sim_detect)

    # 3. 创建抓取规划器（使用模拟检测时，需要适配）
    planner = GraspPlanner(arm, detector)

    # 如果是模拟检测，需要修改 planner 的 find_object_by_name 逻辑
    # 因为 SimDetector 返回的格式和 ObjectDetector 一样，所以应该直接能用

    # 4. 启动 Web GUI
    web_gui = None
    if not args.no_web:
        web_gui = WebGUI(arm=arm, detector=detector, planner=planner)
        web_gui.start()

    # 5. 主循环
    print("\n🚀 系统启动完成!")
    print(f"    浏览器打开: http://127.0.0.1:{config.WEB_SERVER_PORT}")
    print("    按 Ctrl+C 退出\n")

    frame_count = 0
    last_time = time.time()
    fps = 0

    try:
        while True:
            # 检测
            if is_sim_detector:
                frame, detections = detector.detect()
            else:
                frame, detections = detector.detect()

            if frame is not None:
                # 更新 Web 界面
                if web_gui:
                    frame_b64 = encode_frame_b64(frame)
                    # 精简 detections
                    dets_clean = []
                    for d in detections:
                        dets_clean.append({
                            'class_name': d['class_name'],
                            'confidence': d['confidence'],
                            'bbox': d['bbox'],
                            'center': d['center'],
                        })
                    web_gui.update_frame(frame_b64, dets_clean, planner.get_state())

            # FPS
            frame_count += 1
            if frame_count % 30 == 0:
                now = time.time()
                fps = 30 / (now - last_time)
                last_time = now
                print(f"\r📷 FPS: {fps:.1f}  |  物体: {len(detections)}  |  状态: {planner.get_state()}     ",
                      end='')

            time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n\n👋 正在退出...")
    finally:
        if web_gui:
            web_gui.stop()
        arm.disconnect()
        if hasattr(detector, 'release'):
            detector.release()
        print("✅ 已安全退出")


if __name__ == "__main__":
    main()
