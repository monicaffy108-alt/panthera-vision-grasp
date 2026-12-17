"""快速测试：所有模块能不能正常加载"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

print("1. 加载配置...", end=" ")
import config
print("✅")

print("2. 加载仿真机械臂...", end=" ")
from arm.sim_arm import SimArm
arm = SimArm()
if not arm.connect():
    print("❌ 连接失败")
    sys.exit(1)
print("✅")

print("3. 加载目标检测...", end=" ")
from vision.detector import ObjectDetector
det = ObjectDetector()
det.set_sim_arm(arm)
if not det.load_model():
    print("❌ 模型加载失败")
    sys.exit(1)
print("✅")

print("4. 测试渲染一帧...", end=" ")
frame = det.get_frame()
if frame is None:
    print("❌ 渲染失败")
else:
    print(f"✅ ({frame.shape[1]}x{frame.shape[0]})")

print("5. 测试目标检测...", end=" ")
img, dets = det.detect(frame)
print(f"✅ 检测到 {len(dets)} 个物体")
for d in dets[:3]:
    print(f"   - {d['class_name']}: {d['confidence']:.2f}")

print("6. 加载抓取规划器...", end=" ")
from planner.grasp_planner import GraspPlanner
planner = GraspPlanner(arm, det)
print("✅")

print("7. 测试关节控制...", end=" ")
angles = arm.get_joint_angles()
print(f"✅ 当前角度: {[round(a,1) for a in angles]}")

print("8. 测试末端位置...", end=" ")
pos, ori = arm.get_ee_pose()
print(f"✅ 位置: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

print("\n🎉 所有模块加载成功!")
print(f"   机械臂模式: 仿真")
print(f"   检测模型: YOLOv8n")
print(f"   桌面物体: {len(dets)} 个检测到")
print()
print("运行完整系统:")
print("  python main.py --no-viewer    (无 viewer)")
print("  python main.py                (带 viewer)")

arm.disconnect()
