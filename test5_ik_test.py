"""
测试5：手动输入目标角度，验证 IK
在终端输入 x y z，机械臂会移动到那个位置
"""
import mujoco
import mujoco.viewer
import numpy as np
import threading
import time

XML = """
<mujoco model="arm_ik_test">
  <compiler angle="degree"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.9 0.9 0.9"/>
  </visual>
  
  <default>
    <geom contype="1" conaffinity="1" condim="3" friction="0.8 0.1 0.1"/>
    <joint damping="1"/>
  </default>
  
  <worldbody>
    <light pos="0.6 -0.8 1.2" dir="-0.5 0.7 -0.9"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.75 0.78 0.72 1"/>
    
    <body name="table" pos="0 0 0">
      <geom type="box" size="0.6 0.6 0.04" pos="0.35 0 0.02" rgba="0.6 0.45 0.3 1"/>
    </body>
    
    <!-- 机械臂 -->
    <body name="base" pos="0 0 0.04">
      <geom type="cylinder" size="0.07 0.04" rgba="0.25 0.25 0.3 1"/>
      
      <body name="link1" pos="0 0 0.04">
        <joint name="J1" type="hinge" axis="0 0 1" range="-180 180" damping="1"/>
        <geom type="cylinder" size="0.05 0.06" rgba="0.4 0.4 0.5 1"/>
        
        <body name="link2" pos="0 0 0.06">
          <joint name="J2" type="hinge" axis="0 1 0" range="-110 110" damping="1"/>
          <geom type="box" size="0.05 0.05 0.18" pos="0 0 0.18" rgba="0.65 0.4 0.85 1"/>
          
          <body name="link3" pos="0 0 0.36">
            <joint name="J3" type="hinge" axis="0 1 0" range="-130 70" damping="1"/>
            <geom type="box" size="0.04 0.04 0.17" pos="0 0 0.17" rgba="0.4 0.6 0.95 1"/>
            
            <body name="link4" pos="0 0 0.34">
              <joint name="J4" type="hinge" axis="0 0 1" range="-180 180" damping="0.5"/>
              <geom type="cylinder" size="0.03 0.035" rgba="0.45 0.45 0.55 1"/>
              
              <body name="link5" pos="0 0 0.035">
                <joint name="J5" type="hinge" axis="0 1 0" range="-100 100" damping="0.5"/>
                <geom type="box" size="0.035 0.035 0.06" pos="0 0 0.06" rgba="0.6 0.5 0.75 1"/>
                
                <body name="link6" pos="0 0 0.12">
                  <joint name="J6" type="hinge" axis="0 0 1" range="-360 360" damping="0.5"/>
                  <geom type="cylinder" size="0.025 0.02" rgba="0.4 0.4 0.5 1"/>
                  
                  <!-- 末端标记点（黄球） -->
                  <body name="ee_marker" pos="0 0 0.15">
                    <geom type="sphere" size="0.015" rgba="1 1 0 1" contype="0" conaffinity="0"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    
    <!-- 目标标记（红球） -->
    <body name="target" pos="0.5 0.1 0.2">
      <geom type="sphere" size="0.02" rgba="1 0 0 0.8" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  
  <actuator>
    <motor name="m1" joint="J1" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m2" joint="J2" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m3" joint="J3" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m4" joint="J4" gear="8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m5" joint="J5" gear="8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m6" joint="J6" gear="5" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

# 机械臂尺寸（从 XML 里量出来的）
BASE_H = 0.14   # J2 关节的高度（base 0.04 + link1 0.04 + link2.pos 0.06）
L1 = 0.36       # J2 到 J3 的距离
L2 = 0.34       # J3 到 J4 的距离（差不多到末端）
EE_OFFSET = 0.18  # J5 到末端黄球的距离（估算）


def ik(x, y, z):
    """
    3DOF 逆运动学
    输入: 末端目标位置 (x, y, z)
    输出: (J1, J2, J3, J5) 角度（度）
    """
    r = np.sqrt(x*x + y*y)
    h = z - BASE_H
    
    j1 = np.degrees(np.arctan2(y, x))
    
    d = np.sqrt(r*r + h*h)
    d = np.clip(d, abs(L1-L2)+0.02, L1+L2-0.02)
    
    # 余弦定理
    cos_q = (L1*L1 + L2*L2 - d*d) / (2*L1*L2)
    cos_q = np.clip(cos_q, -1, 1)
    q_inner = np.arccos(cos_q)  # 肘内角（弧度）
    
    cos_a = (L1*L1 + d*d - L2*L2) / (2*L1*d)
    cos_a = np.clip(cos_a, -1, 1)
    a = np.arccos(cos_a)  # 大臂与目标连线的夹角
    
    # 目标方向角（相对于水平面的仰角）
    elev = np.arctan2(h, r)
    
    # 大臂仰角 = 目标仰角 + 大臂偏角
    upper_elev = elev + a
    
    # J2: 0=竖直向上，负=向前弯
    # upper_elev = 90° (竖直向上) → J2 = 0
    # upper_elev = 0° (水平向前) → J2 = -90
    j2 = np.degrees(upper_elev) - 90
    
    # J3: 小臂相对于大臂的角度
    # 伸直时 q_inner = 180° → J3 = 0
    # 弯曲时 q_inner < 180° → J3 为负（向下弯）
    j3 = -(180 - np.degrees(q_inner))
    
    # J5: 手腕俯仰，让末端竖直向下
    # J2 + J3 + J5 = -90 (末端朝下)
    j5 = -90 - j2 - j3
    
    return j1, j2, j3, j5


# 全局目标
target_deg = np.array([0, -30, 30, 0, -60, 0])


def control_cb(model, data):
    """PD 控制到目标角度"""
    kp = 0.3
    for i in range(6):
        q = np.degrees(data.joint(f'J{i+1}').qpos[0])
        err = target_deg[i] - q
        data.ctrl[i] = np.clip(kp * err, -3, 3)


def input_thread():
    global target_deg
    time.sleep(0.5)
    print()
    print("=" * 50)
    print("IK 测试控制台")
    print("=" * 50)
    print("输入格式: x y z （单位：米）")
    print("例子: 0.5 0.1 0.1")
    print("输入 h 回到待命位")
    print("输入 q 退出")
    print("=" * 50)
    print()
    
    while True:
        try:
            cmd = input("目标位置 > ").strip().lower()
        except EOFError:
            break
        
        if not cmd:
            continue
        if cmd == 'q':
            print("退出")
            break
        if cmd == 'h':
            target_deg = np.array([0, -35, 25, 0, -80, 0])
            print("  → 待命位")
            continue
        
        parts = cmd.split()
        if len(parts) != 3:
            print("  请输入三个数字: x y z")
            continue
        
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            print("  输入错误，请输入数字")
            continue
        
        j1, j2, j3, j5 = ik(x, y, z)
        target_deg = np.array([j1, j2, j3, 0, j5, 0])
        print(f"  → J1={j1:.1f}° J2={j2:.1f}° J3={j3:.1f}° J5={j5:.1f}°")
        print(f"  （末端应该移动到 x={x:.3f} y={y:.3f} z={z:.3f}）")
        print(f"  黄色小球是实际末端位置，对比一下准不准")


def main():
    print("加载模型...")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    # 初始化
    for _ in range(200):
        mujoco.mj_step(model, data)
    
    mujoco.set_mjcb_control(control_cb)
    
    t = threading.Thread(target=input_thread, daemon=True)
    t.start()
    
    print("打开 viewer...")
    print("黄色小球 = 机械臂末端实际位置")
    print("红色小球 = 参考目标点 (0.5, 0.1, 0.2)")
    print()
    
    try:
        mujoco.viewer.launch(model, data)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
    
    print("结束")


if __name__ == "__main__":
    main()
