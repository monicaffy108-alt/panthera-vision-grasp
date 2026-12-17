"""
不打开 viewer，纯后台跑 10 秒，看看会不会报错
"""
import mujoco
import numpy as np
import sys

# 直接读取 test4 的 XML 和函数
exec(open('test4_grasp_demo.py').read().split('def main():')[0])

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

# 稳定初始化
for _ in range(200):
    mujoco.mj_step(model, data)

print("开始仿真 10 秒...")
print()

t = 0.0
dt = model.opt.timestep
errors = []

for step in range(int(10.0 / dt)):
    try:
        control_cb(model, data)
        mujoco.mj_step(model, data)
        t += dt
    except Exception as e:
        errors.append((step, str(e)))
        if len(errors) >= 5:
            break

print()
print(f"仿真结束，总时长: {t:.2f}s")
print(f"步数: {int(t/dt)}")
print(f"错误数: {len(errors)}")

if errors:
    print("\n前5个错误:")
    for i, (step, err) in enumerate(errors):
        print(f"  [{i}] step {step}: {err}")
else:
    print("✅ 没有错误，仿真运行正常")

# 检查物体位置
print()
cup_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cup')
cup_pos = data.xpos[cup_id]
print(f"杯子最终位置: ({cup_pos[0]:.3f}, {cup_pos[1]:.3f}, {cup_pos[2]:.3f})")
print(f"杯子高度: {cup_pos[2]:.3f}m (如果在桌子上应该约0.09m)")
