# panthera-vision-grasp

> 基于 Panthera-HT 六轴机械臂的视觉引导抓取系统
> Vision-guided robotic arm grasping system with YOLO detection and MuJoCo simulation

## ✨ 功能特性

### 🎯 核心功能
- **视觉引导抓取**：YOLOv8 目标检测 → 手眼坐标变换 → 机械臂抓取
- **仿真环境**：MuJoCo 物理仿真，提前验证算法
- **真机部署**：支持 Panthera-HT 机械臂真机控制
- **实时 GUI**：Web 端可视化界面，显示检测结果和抓取状态

### 🌟 亮点功能
- **语音/文字指令抓取**："帮我拿起红色的杯子" → AI 理解指令 → 定位物体 → 抓取
- **多物体分拣**：按类别/颜色将物体分拣到不同区域
- **批量抓取计数**：连续抓取多个物体，统计成功率

## 🏗️ 项目结构

```
panthera-vision-grasp/
├── configs/                  # 配置文件
│   └── objects.yaml          # 可抓取物体定义
├── models/                   # 机器人模型
│   ├── panthera_ht/          # Panthera-HT 机械臂 URDF
│   └── objects/              # 物体模型（杯子、瓶子等）
├── sim/                      # 仿真环境
│   ├── scene.py              # 场景搭建
│   └── controller.py         # 机械臂控制器
├── vision/                   # 视觉模块
│   ├── detector.py           # YOLO 目标检测
│   └── hand_eye.py           # 手眼标定
├── robot/                    # 机器人控制
│   ├── base_robot.py         # 基类（仿真/真机通用接口）
│   ├── sim_robot.py          # 仿真机械臂
│   └── real_robot.py         # 真机（Panthera-HT SDK）
├── nlp/                      # 自然语言理解
│   └── command_parser.py     # 指令解析
├── gui/                      # 界面
│   ├── web_gui.html          # Web 版仿真界面
│   └── app.py                # 后端服务
├── scripts/                  # 工具脚本
│   ├── calibrate_hand_eye.py # 手眼标定
│   └── demo_grasp.py         # 抓取演示
├── tests/                    # 测试
├── requirements.txt          # Python 依赖
└── README.md
```

## 🚀 快速开始

### 安装依赖
```bash
pip install -r requirements.txt
```

### 运行仿真 Demo
```bash
python scripts/demo_grasp.py --sim
```

### 运行真机 Demo
```bash
python scripts/demo_grasp.py --real --ip 192.168.1.100
```

### 启动 Web GUI
```bash
python gui/app.py
# 打开 http://localhost:8000
```

## 🤖 硬件清单

### 必带
- 笔记本电脑
- USB 摄像头（720p 及以上）
- 标定板（棋盘格 9x6）

### 现场申领
- Panthera-HT 六轴机械臂（含夹爪）
- STACK ANYWAY 开发套件

## 📅 黑客松三天计划

### Day 1：环境搭建 + 视觉
- [ ] 机械臂 SDK 跑通，基础控制
- [ ] 摄像头画面采集
- [ ] 手眼标定
- [ ] YOLO 目标检测验证

### Day 2：抓取 + 升级功能
- [ ] 单物体稳定抓取
- [ ] 语音/文字指令解析
- [ ] 多物体分拣

### Day 3：Demo 打磨 + 路演
- [ ] 完整流程联调
- [ ] GUI 界面优化
- [ ] 路演准备

## 📚 技术栈

- **控制**：Python + Panthera-HT SDK
- **视觉**：YOLOv8 + OpenCV
- **仿真**：MuJoCo
- **界面**：React / 纯 HTML
- **NLP**：Whisper (ASR) + LLM API

## 📄 License

MIT License
