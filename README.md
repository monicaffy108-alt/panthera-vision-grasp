# panthera-vision-grasp

> Vision-guided 6-axis robotic arm grasping system with YOLO detection, MuJoCo simulation, and natural language command control.
>
> Built for the **VentureD Hackathon 2027 Shanghai** — designed to run on both simulation and real Panthera-HT hardware.

---

## ✨ Features

### Core Functionality
- **Vision-guided grasping** — YOLOv8 object detection → hand-eye coordination → robotic arm pick-and-place
- **MuJoCo simulation** — physics-based simulation for algorithm validation without hardware
- **Real robot support** — compatible with Panthera-HT 6-axis robotic arm (SDK integration ready)
- **Real-time visualization** — web-based GUI showing detection results and grasp status

### Highlights
- **Natural language command control** — "Pick up the red cup" → NLP parsing → object localization → grasp execution
- **Multi-object sorting** — sort objects by category/color into different zones
- **Color-aware detection** — YOLO + HSV color classification for fine-grained target selection
- **Modular architecture** — easy to switch between simulation and real robot modes

---

## 🏗️ Project Structure

```
panthera-vision-grasp/
├── sim/                      # MuJoCo simulation environment
│   ├── __init__.py
│   └── grasp_scene.py        # 6-DOF arm + tabletop objects + pick-and-place
├── vision/                   # Computer vision module
│   ├── __init__.py
│   └── detector.py           # YOLOv8 detection + color recognition
├── nlp/                      # Natural language command parsing
│   ├── __init__.py
│   └── command_parser.py     # Chinese/English command → structured action
├── scripts/
│   └── demo_grasp.py         # Demo entry point (single / sort / command modes)
├── 01_yolo_demo.py           # YOLO webcam detection demo
├── 02_hand_eye_calibration.py  # Hand-eye calibration template
├── 03_arm_controller.py      # Real robot controller template
├── 04_vision_grasp_main.py   # Full vision-grasp pipeline
├── 05_gui_demo.py            # Tkinter GUI template
├── simulation_demo.html      # Interactive web-based simulation UI
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/monicaffy108-alt/panthera-vision-grasp.git
cd panthera-vision-grasp

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Simulation Demo

```bash
# Single object grasp (default: cup)
python scripts/demo_grasp.py --mode single --obj cup

# Multi-object sorting
python scripts/demo_grasp.py --mode sort

# Natural language command
python scripts/demo_grasp.py --mode command --cmd "Put the red box on the right"
```

### Run YOLO Webcam Demo

```bash
python 01_yolo_demo.py
```

### Try the Interactive Web UI

Open `simulation_demo.html` in your browser for a visual demo with animated robot arm and detection boxes.

---

## 🎯 Demo Modes

### 1. Single Object Grasp
Detect and grasp a single target object. Validates the full vision-to-action pipeline.

### 2. Multi-Object Sorting
Detect multiple objects on the table and sort them by color (warm colors left, cool colors right) or by category.

### 3. Natural Language Command
Parse spoken or typed commands like:
- *"Pick up the cup"*
- *"Grab the red bottle"*
- *"Put the green box on the left"*
- *"Sort all red objects to the right"*

---

## 🤖 Hardware

### Required (bring your own)
- Laptop (macOS / Linux / Windows)
- USB webcam (720p or better)
- Chessboard calibration pattern (9x6)

### Provided at hackathon
- Panthera-HT 6-axis robotic arm with gripper
- STACK ANYWAY 45-in-1 development kit

---

## 📅 Hackathon Roadmap

### Day 1: Setup & Vision
- [ ] Robot SDK setup and basic control
- [ ] Camera calibration and image capture
- [ ] Hand-eye calibration
- [ ] YOLO detection validation on real objects

### Day 2: Grasping & Features
- [ ] Stable single-object grasping
- [ ] Natural language command integration
- [ ] Multi-object sorting pipeline

### Day 3: Polish & Pitch
- [ ] End-to-end system integration
- [ ] GUI and demo refinement
- [ ] Presentation preparation

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Robot Control** | Python + Panthera-HT SDK |
| **Vision** | YOLOv8 + OpenCV |
| **Simulation** | MuJoCo 3.x |
| **GUI** | HTML / CSS / JavaScript |
| **NLP** | Rule-based parser + Whisper (ASR, optional) |
| **Calibration** | OpenCV hand-eye calibration |

---

## 📝 Note on Real Robot Deployment

The simulation code uses a simplified 6-DOF arm model. To deploy on the real Panthera-HT:

1. Install the official [Panthera-HT SDK](https://github.com/HighTorque-Robotics/Panthera-HT_Main)
2. Replace the `GraspScene` calls with the real robot SDK API in `03_arm_controller.py`
3. Run hand-eye calibration to get the camera-to-base transform
4. Adjust grasp heights and gripper forces for real-world objects

---

## 📄 License

MIT License — feel free to use and modify for your own robotics projects.

---

<div align="center">
  <sub>Built with ❤️ for VentureD Hackathon 2027</sub>
</div>
