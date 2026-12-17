"""
Web GUI 后端 - 苹果风格设计
"""
import os
import json
import base64
import threading
import time
from typing import Optional
from flask import Flask, jsonify, request, render_template_string

import config


class WebGUI:
    """Web 控制界面"""

    def __init__(self, arm=None, detector=None, planner=None, sim_detector=None):
        self.arm = arm
        self.detector = detector
        self.planner = planner
        self.sim_detector = sim_detector

        self.app = Flask(__name__)
        self._setup_routes()

        self._server_thread = None
        self._running = False

        # 最新状态缓存
        self._status_lock = threading.Lock()
        self._latest_frame_b64 = None
        self._latest_detections = []
        self._latest_state = 'idle'

    def _setup_routes(self):
        """设置路由"""

        @self.app.route('/')
        def index():
            return render_template_string(HTML_TEMPLATE)

        @self.app.route('/api/status')
        def get_status():
            """获取系统状态"""
            with self._status_lock:
                arm_connected = self.arm.is_connected() if self.arm else False
                try:
                    joint_angles = self.arm.get_joint_angles().tolist() if self.arm else []
                except:
                    joint_angles = []
                try:
                    ee_pos = self.arm.get_ee_pose()[0].tolist() if self.arm else []
                except:
                    ee_pos = []
                try:
                    gripper = self.arm.get_gripper() if self.arm else 0
                except:
                    gripper = 0

            return jsonify({
                'arm_connected': arm_connected,
                'joint_angles': joint_angles,
                'ee_pos': ee_pos,
                'gripper': gripper,
                'state': self._latest_state,
                'detections': self._latest_detections,
                'mode': config.ARM_MODE,
            })

        @self.app.route('/api/frame')
        def get_frame():
            """获取最新摄像头画面（base64）"""
            with self._status_lock:
                if self._latest_frame_b64:
                    return jsonify({'frame': self._latest_frame_b64})
            return jsonify({'frame': None})

        @self.app.route('/api/grasp', methods=['POST'])
        def api_grasp():
            """执行抓取"""
            data = request.get_json() or {}
            target = data.get('target', '')

            def _task():
                if self.planner:
                    try:
                        self.planner.grasp_and_place(target_name=target if target else None)
                    except Exception as e:
                        print(f"[WebGUI] 抓取错误: {e}")

            t = threading.Thread(target=_task, daemon=True)
            t.start()
            return jsonify({'success': True, 'message': f'开始抓取: {target or "自动选择"}'})

        @self.app.route('/api/sort', methods=['POST'])
        def api_sort():
            """执行分拣"""
            def _task():
                if self.planner:
                    try:
                        self.planner.sort_objects()
                    except Exception as e:
                        print(f"[WebGUI] 分拣错误: {e}")

            t = threading.Thread(target=_task, daemon=True)
            t.start()
            return jsonify({'success': True, 'message': '开始分拣'})

        @self.app.route('/api/home', methods=['POST'])
        def api_home():
            """回零位"""
            if self.arm:
                try:
                    self.arm.home()
                except:
                    pass
            return jsonify({'success': True})

        @self.app.route('/api/stop', methods=['POST'])
        def api_stop():
            """急停"""
            if self.arm:
                try:
                    self.arm.stop()
                except:
                    pass
            return jsonify({'success': True})

        @self.app.route('/api/gripper', methods=['POST'])
        def api_gripper():
            """控制夹爪"""
            data = request.get_json() or {}
            ratio = float(data.get('ratio', 0.5))
            if self.arm:
                try:
                    self.arm.set_gripper(ratio)
                except:
                    pass
            return jsonify({'success': True})

    def update_frame(self, frame_b64: str, detections: list, state: str):
        """更新最新帧（由主循环调用）"""
        with self._status_lock:
            self._latest_frame_b64 = frame_b64
            self._latest_detections = detections
            self._latest_state = state

    def start(self, host: str = None, port: int = None):
        """启动 Web 服务器"""
        host = host or config.WEB_SERVER_HOST
        port = port or config.WEB_SERVER_PORT
        self._running = True

        def _run():
            print(f"[WebGUI] Web 界面: http://127.0.0.1:{port}")
            self.app.run(host=host, port=port, debug=False, threaded=True)

        self._server_thread = threading.Thread(target=_run, daemon=True)
        self._server_thread.start()
        time.sleep(0.5)

    def stop(self):
        self._running = False


# ==================== 前端 HTML（苹果风格）====================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Vision Grasp · 视觉引导机械臂系统</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }

  :root {
    --bg-primary: #f5f5f7;
    --bg-secondary: #ffffff;
    --bg-tertiary: #fafafa;
    --text-primary: #1d1d1f;
    --text-secondary: #6e6e73;
    --text-tertiary: #86868b;
    --accent-blue: #0071e3;
    --accent-blue-hover: #0077ed;
    --accent-green: #34c759;
    --accent-orange: #ff9500;
    --accent-red: #ff3b30;
    --border: #d2d2d7;
    --border-light: #e8e8ed;
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.06);
    --shadow-md: 0 4px 16px rgba(0,0,0,0.08);
    --shadow-lg: 0 8px 32px rgba(0,0,0,0.1);
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 18px;
    --radius-xl: 24px;
  }

  @media (prefers-color-scheme: dark) {
    :root {
      --bg-primary: #000000;
      --bg-secondary: #1c1c1e;
      --bg-tertiary: #2c2c2e;
      --text-primary: #f5f5f7;
      --text-secondary: #a1a1a6;
      --text-tertiary: #86868b;
      --border: #38383a;
      --border-light: #2c2c2e;
      --shadow-sm: 0 1px 3px rgba(0,0,0,0.3);
      --shadow-md: 0 4px 16px rgba(0,0,0,0.4);
      --shadow-lg: 0 8px 32px rgba(0,0,0,0.5);
    }
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text',
                 'Helvetica Neue', Helvetica, Arial, sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    height: 100vh;
    overflow: hidden;
  }

  .app {
    display: grid;
    grid-template-rows: 52px 1fr;
    height: 100vh;
  }

  /* ========== 顶部导航 ========== */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 24px;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border-light);
    backdrop-filter: saturate(180%) blur(20px);
    -webkit-backdrop-filter: saturate(180%) blur(20px);
    position: sticky;
    top: 0;
    z-index: 100;
  }

  .topbar-left {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .logo-icon {
    width: 28px;
    height: 28px;
    background: linear-gradient(135deg, #0071e3, #5856d6);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 14px;
    font-weight: 700;
  }

  .app-title {
    font-size: 15px;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.2px;
  }

  .app-subtitle {
    font-size: 12px;
    color: var(--text-tertiary);
    margin-left: 8px;
  }

  .topbar-right {
    display: flex;
    align-items: center;
    gap: 16px;
  }

  .status-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    background: rgba(52, 199, 89, 0.12);
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    color: var(--accent-green);
  }

  .status-pill.busy {
    background: rgba(255, 149, 0, 0.12);
    color: var(--accent-orange);
  }

  .status-pill.error {
    background: rgba(255, 59, 48, 0.12);
    color: var(--accent-red);
  }

  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
    animation: pulse 2s infinite;
  }

  .status-pill.busy .status-dot {
    animation: pulse 1s infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }

  .mode-tag {
    font-size: 11px;
    color: var(--text-tertiary);
    padding: 4px 10px;
    background: var(--bg-tertiary);
    border-radius: 6px;
    border: 1px solid var(--border-light);
  }

  /* ========== 主体布局 ========== */
  .main {
    display: grid;
    grid-template-columns: 1fr 400px;
    gap: 16px;
    padding: 16px;
    overflow: hidden;
  }

  /* ========== 视频区域 ========== */
  .video-section {
    background: var(--bg-secondary);
    border-radius: var(--radius-lg);
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    border: 1px solid var(--border-light);
    display: flex;
    flex-direction: column;
    position: relative;
  }

  .video-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 20px;
    border-bottom: 1px solid var(--border-light);
  }

  .video-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .video-badges {
    display: flex;
    gap: 8px;
  }

  .video-badge {
    font-size: 11px;
    padding: 3px 9px;
    border-radius: 6px;
    background: var(--bg-tertiary);
    color: var(--text-secondary);
    font-weight: 500;
  }

  .video-badge.green {
    background: rgba(52, 199, 89, 0.12);
    color: var(--accent-green);
  }

  .video-container {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #000;
    position: relative;
    min-height: 0;
  }

  #video-frame {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }

  .video-overlay-info {
    position: absolute;
    bottom: 16px;
    left: 16px;
    display: flex;
    gap: 10px;
  }

  .info-chip {
    background: rgba(0,0,0,0.7);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 11px;
    color: rgba(255,255,255,0.9);
    font-variant-numeric: tabular-nums;
    border: 1px solid rgba(255,255,255,0.1);
  }

  .info-chip .label {
    color: rgba(255,255,255,0.5);
    margin-right: 4px;
  }

  .info-chip .val {
    color: #34c759;
    font-weight: 500;
  }

  .no-video {
    color: #555;
    font-size: 14px;
  }

  /* ========== 右侧控制面板 ========== */
  .side-panel {
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
    padding-right: 4px;
  }

  .side-panel::-webkit-scrollbar { width: 5px; }
  .side-panel::-webkit-scrollbar-track { background: transparent; }
  .side-panel::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 3px;
  }

  .card {
    background: var(--bg-secondary);
    border-radius: var(--radius-md);
    padding: 18px;
    box-shadow: var(--shadow-sm);
    border: 1px solid var(--border-light);
  }

  .card-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 14px;
    letter-spacing: -0.1px;
  }

  /* ========== 按钮 ========== */
  .btn {
    width: 100%;
    padding: 11px 16px;
    border: none;
    border-radius: var(--radius-sm);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
    font-family: inherit;
    margin-bottom: 8px;
  }

  .btn:last-child { margin-bottom: 0; }

  .btn-primary {
    background: var(--accent-blue);
    color: white;
  }
  .btn-primary:hover { background: var(--accent-blue-hover); }
  .btn-primary:active { transform: scale(0.98); }

  .btn-secondary {
    background: var(--bg-tertiary);
    color: var(--text-primary);
    border: 1px solid var(--border);
  }
  .btn-secondary:hover { background: var(--border-light); }
  .btn-secondary:active { transform: scale(0.98); }

  .btn-danger {
    background: rgba(255, 59, 48, 0.1);
    color: var(--accent-red);
    border: 1px solid rgba(255, 59, 48, 0.2);
  }
  .btn-danger:hover { background: rgba(255, 59, 48, 0.15); }
  .btn-danger:active { transform: scale(0.98); }

  .btn-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 8px;
  }
  .btn-row .btn { margin-bottom: 0; }

  /* ========== 选择器 ========== */
  .select-wrap {
    position: relative;
    margin-bottom: 10px;
  }

  select {
    width: 100%;
    padding: 10px 32px 10px 12px;
    background: var(--bg-tertiary);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    color: var(--text-primary);
    font-size: 13px;
    font-family: inherit;
    appearance: none;
    -webkit-appearance: none;
    cursor: pointer;
    transition: border-color 0.15s;
  }

  select:hover {
    border-color: var(--text-tertiary);
  }

  select:focus {
    outline: none;
    border-color: var(--accent-blue);
    box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.15);
  }

  .select-wrap::after {
    content: '';
    position: absolute;
    right: 12px;
    top: 50%;
    transform: translateY(-50%);
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid var(--text-tertiary);
    pointer-events: none;
  }

  /* ========== 检测列表 ========== */
  .det-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 200px;
    overflow-y: auto;
  }

  .det-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    background: var(--bg-tertiary);
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s;
    border: 1px solid transparent;
  }

  .det-item:hover {
    background: var(--border-light);
    border-color: var(--border);
  }

  .det-color {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }

  .det-name {
    flex: 1;
    font-size: 13px;
    font-weight: 500;
    color: var(--text-primary);
    text-transform: capitalize;
  }

  .det-conf {
    font-size: 11px;
    color: var(--accent-green);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  .det-empty {
    text-align: center;
    padding: 24px 12px;
    color: var(--text-tertiary);
    font-size: 12px;
  }

  /* ========== 夹爪滑块 ========== */
  .slider-section {
    margin-top: 4px;
  }

  .slider-label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--text-secondary);
    margin-bottom: 8px;
  }

  .slider-val {
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
  }

  input[type="range"] {
    width: 100%;
    height: 4px;
    -webkit-appearance: none;
    appearance: none;
    background: var(--border);
    border-radius: 2px;
    outline: none;
  }

  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: white;
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    cursor: pointer;
    transition: transform 0.1s;
  }

  input[type="range"]::-webkit-slider-thumb:hover {
    transform: scale(1.1);
  }

  /* ========== 状态网格 ========== */
  .status-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .status-item {
    background: var(--bg-tertiary);
    padding: 10px 12px;
    border-radius: 8px;
  }

  .status-item .k {
    font-size: 10px;
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 3px;
  }

  .status-item .v {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
  }

  .status-item .v.good { color: var(--accent-green); }
  .status-item .v.bad { color: var(--accent-red); }

  /* ========== 关节角度 ========== */
  .joint-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }

  .joint-item {
    text-align: center;
    padding: 8px 4px;
    background: var(--bg-tertiary);
    border-radius: 6px;
  }

  .joint-item .jname {
    font-size: 10px;
    color: var(--text-tertiary);
    margin-bottom: 2px;
  }

  .joint-item .jval {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
  }

  /* ========== 统计 ========== */
  .stats-row {
    display: flex;
    gap: 10px;
    margin-bottom: 14px;
  }

  .stat-card {
    flex: 1;
    text-align: center;
    padding: 10px;
    background: var(--bg-tertiary);
    border-radius: 8px;
  }

  .stat-num {
    font-size: 20px;
    font-weight: 700;
    color: var(--accent-blue);
    letter-spacing: -0.5px;
  }

  .stat-label {
    font-size: 10px;
    color: var(--text-tertiary);
    margin-top: 2px;
  }
</style>
</head>
<body>
<div class="app">
  <!-- 顶部导航 -->
  <div class="topbar">
    <div class="topbar-left">
      <div class="logo-icon">VG</div>
      <div>
        <span class="app-title">Vision Grasp</span>
        <span class="app-subtitle">视觉引导机械臂系统</span>
      </div>
    </div>
    <div class="topbar-right">
      <span class="mode-tag" id="mode-tag">仿真模式</span>
      <div class="status-pill" id="status-pill">
        <span class="status-dot"></span>
        <span id="status-text">就绪</span>
      </div>
    </div>
  </div>

  <!-- 主体 -->
  <div class="main">
    <!-- 视频区 -->
    <div class="video-section">
      <div class="video-header">
        <span class="video-title">实时画面</span>
        <div class="video-badges">
          <span class="video-badge green" id="det-badge">检测中</span>
          <span class="video-badge" id="obj-count">0 物体</span>
        </div>
      </div>
      <div class="video-container">
        <img id="video-frame" alt="camera feed" />
        <div class="video-overlay-info">
          <div class="info-chip"><span class="label">X</span><span class="val" id="ee-x">0.000</span></div>
          <div class="info-chip"><span class="label">Y</span><span class="val" id="ee-y">0.000</span></div>
          <div class="info-chip"><span class="label">Z</span><span class="val" id="ee-z">0.000</span></div>
          <div class="info-chip"><span class="label">FPS</span><span class="val" id="fps-val">--</span></div>
        </div>
      </div>
    </div>

    <!-- 右侧面板 -->
    <div class="side-panel">
      <!-- 抓取控制 -->
      <div class="card">
        <div class="card-title">抓取控制</div>
        <div class="select-wrap">
          <select id="target-select">
            <option value="">自动选择（置信度最高）</option>
          </select>
        </div>
        <button class="btn btn-primary" onclick="doGrasp()">▶ 执行抓取并放置</button>
        <button class="btn btn-secondary" onclick="doSort()">📦 自动分拣所有物体</button>
      </div>

      <!-- 手动控制 -->
      <div class="card">
        <div class="card-title">手动控制</div>
        <div class="btn-row">
          <button class="btn btn-secondary" onclick="doHome()">🏠 回零位</button>
          <button class="btn btn-danger" onclick="doStop()">🛑 急停</button>
        </div>
        <div class="slider-section">
          <div class="slider-label">
            <span>夹爪开合度</span>
            <span class="slider-val" id="gripper-val">50%</span>
          </div>
          <input type="range" id="gripper-slider" min="0" max="100" value="50"
                 oninput="onGripperChange(this.value/100)" onchange="setGripper(this.value/100)">
        </div>
      </div>

      <!-- 检测结果 -->
      <div class="card">
        <div class="card-title">检测结果</div>
        <div class="stats-row">
          <div class="stat-card">
            <div class="stat-num" id="det-count-num">0</div>
            <div class="stat-label">检测到物体</div>
          </div>
          <div class="stat-card">
            <div class="stat-num" id="grab-count">0</div>
            <div class="stat-label">已抓取</div>
          </div>
        </div>
        <div class="det-list" id="det-list">
          <div class="det-empty">等待检测...</div>
        </div>
      </div>

      <!-- 系统状态 -->
      <div class="card">
        <div class="card-title">系统状态</div>
        <div class="status-grid" style="margin-bottom: 12px;">
          <div class="status-item">
            <div class="k">机械臂连接</div>
            <div class="v good" id="arm-conn">未连接</div>
          </div>
          <div class="status-item">
            <div class="k">当前阶段</div>
            <div class="v" id="stage-val">就绪</div>
          </div>
        </div>
        <div style="font-size:11px; color:var(--text-tertiary); margin-bottom:8px;">关节角度 (°)</div>
        <div class="joint-grid">
          <div class="joint-item"><div class="jname">J1</div><div class="jval" id="j1">0.0</div></div>
          <div class="joint-item"><div class="jname">J2</div><div class="jval" id="j2">0.0</div></div>
          <div class="joint-item"><div class="jname">J3</div><div class="jval" id="j3">0.0</div></div>
          <div class="joint-item"><div class="jname">J4</div><div class="jval" id="j4">0.0</div></div>
          <div class="joint-item"><div class="jname">J5</div><div class="jval" id="j5">0.0</div></div>
          <div class="joint-item"><div class="jname">J6</div><div class="jval" id="j6">0.0</div></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let grabCount = 0;
let lastState = 'idle';
let frameCount = 0;
let lastFrameTime = Date.now();

// ========== 状态映射 ==========
const stateMap = {
  'idle':        { text: '就绪', cls: '' },
  'detecting':   { text: '检测中', cls: 'busy' },
  'approaching': { text: '接近目标', cls: 'busy' },
  'grasping':    { text: '执行抓取', cls: 'busy' },
  'lifting':     { text: '抬升中', cls: 'busy' },
  'moving':      { text: '搬运中', cls: 'busy' },
  'placing':     { text: '放置中', cls: 'busy' },
  'done':        { text: '完成', cls: '' },
  'failed':      { text: '失败', cls: 'error' },
};

// ========== 状态更新 ==========
async function updateStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();

    // 末端位置
    if (data.ee_pos && data.ee_pos.length >= 3) {
      document.getElementById('ee-x').textContent = data.ee_pos[0].toFixed(3);
      document.getElementById('ee-y').textContent = data.ee_pos[1].toFixed(3);
      document.getElementById('ee-z').textContent = data.ee_pos[2].toFixed(3);
    }

    // 连接状态
    const connEl = document.getElementById('arm-conn');
    connEl.textContent = data.arm_connected ? '已连接' : '未连接';
    connEl.className = 'v ' + (data.arm_connected ? 'good' : 'bad');

    // 模式
    document.getElementById('mode-tag').textContent =
      data.mode === 'sim' ? '仿真模式' : '真机模式';

    // 状态徽章
    const s = stateMap[data.state] || { text: data.state, cls: '' };
    const pill = document.getElementById('status-pill');
    pill.className = 'status-pill ' + s.cls;
    document.getElementById('status-text').textContent = s.text;
    document.getElementById('stage-val').textContent = s.text;

    // 检测完成计数
    if (lastState !== 'done' && data.state === 'done') {
      grabCount++;
      document.getElementById('grab-count').textContent = grabCount;
    }
    lastState = data.state;

    // 关节角度
    if (data.joint_angles && data.joint_angles.length >= 6) {
      for (let i = 1; i <= 6; i++) {
        document.getElementById('j' + i).textContent = data.joint_angles[i-1].toFixed(1);
      }
    }

    // 检测列表
    const dets = data.detections || [];
    document.getElementById('det-count-num').textContent = dets.length;
    document.getElementById('obj-count').textContent = dets.length + ' 物体';

    const listEl = document.getElementById('det-list');
    if (dets.length === 0) {
      listEl.innerHTML = '<div class="det-empty">未检测到物体</div>';
    } else {
      const colors = ['#34c759', '#0071e3', '#ff9500', '#ff3b30', '#af52de', '#5ac8fa', '#ffcc00'];
      listEl.innerHTML = dets.map((d, i) =>
        '<div class="det-item" onclick="selectTarget(\\'' + d.class_name + '\\')">' +
          '<div class="det-color" style="background:' + colors[i % colors.length] + '"></div>' +
          '<div class="det-name">' + d.class_name + '</div>' +
          '<div class="det-conf">' + (d.confidence * 100).toFixed(0) + '%</div>' +
        '</div>'
      ).join('');
    }

    // 更新下拉选择
    const select = document.getElementById('target-select');
    const curVal = select.value;
    const names = [...new Set(dets.map(d => d.class_name))];
    select.innerHTML = '<option value="">自动选择（置信度最高）</option>' +
      names.map(n => '<option value="' + n + '">' + n + '</option>').join('');
    select.value = curVal;

  } catch(e) {}
}

// ========== 画面更新 ==========
async function updateFrame() {
  try {
    const res = await fetch('/api/frame');
    const data = await res.json();
    if (data.frame) {
      document.getElementById('video-frame').src = 'data:image/jpeg;base64,' + data.frame;
      frameCount++;
      const now = Date.now();
      if (now - lastFrameTime >= 1000) {
        document.getElementById('fps-val').textContent = frameCount;
        frameCount = 0;
        lastFrameTime = now;
      }
    }
  } catch(e) {}
}

// ========== 操作 ==========
async function doGrasp() {
  const target = document.getElementById('target-select').value;
  await fetch('/api/grasp', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target: target })
  });
}

async function doSort() {
  await fetch('/api/sort', { method: 'POST' });
}

async function doHome() {
  await fetch('/api/home', { method: 'POST' });
}

async function doStop() {
  await fetch('/api/stop', { method: 'POST' });
}

function onGripperChange(ratio) {
  document.getElementById('gripper-val').textContent = Math.round(ratio * 100) + '%';
}

let gripperTimeout = null;
async function setGripper(ratio) {
  document.getElementById('gripper-val').textContent = Math.round(ratio * 100) + '%';
  if (gripperTimeout) clearTimeout(gripperTimeout);
  gripperTimeout = setTimeout(async () => {
    await fetch('/api/gripper', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ratio: ratio })
    });
  }, 100);
}

function selectTarget(name) {
  document.getElementById('target-select').value = name;
}

// 定时刷新
setInterval(updateStatus, 200);
setInterval(updateFrame, 120);
updateStatus();
</script>
</body>
</html>
"""
