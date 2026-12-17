"""
终端控制调角度
- viewer 显示机械臂
- 在终端输入命令调整关节角度
- 找到正确位置后保存下来
"""
import mujoco
import mujoco.viewer
import numpy as np
import threading
import time

XML = """
<mujoco model="arm_tune">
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
                  
                  <!-- 夹爪 -->
                  <body name="gripper" pos="0 0 0.02">
                    <geom type="box" size="0.05 0.03 0.025" rgba="0.3 0.3 0.35 1"/>
                    
                    <body name="finger_L" pos="0.025 0 0.025">
                      <joint name="finger_L" type="hinge" axis="0 1 0" range="-40 10" damping="0.5"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                    </body>
                    
                    <body name="finger_R" pos="-0.025 0 0.025">
                      <joint name="finger_R" type="hinge" axis="0 1 0" range="-10 40" damping="0.5"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    
    <!-- 物体 -->
    <body name="cup" pos="0.5 0.05 0.09">
      <freejoint/>
      <geom type="cylinder" size="0.03 0.06" rgba="0.2 0.5 1 0.95" mass="0.05"/>
    </body>
  </worldbody>
  
  <actuator>
    <motor name="m1" joint="J1" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m2" joint="J2" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m3" joint="J3" gear="30" ctrllimited="true" ctrlrange="-3 3"/>
    <motor name="m4" joint="J4" gear="8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m5" joint="J5" gear="8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m6" joint="J6" gear="5" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="mg_L" joint="finger_L" gear="3" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="mg_R" joint="finger_R" gear="3" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


# 目标角度
target = np.array([0.0, -35.0, 25.0, 0.0, -80.0, 0.0])
grip = 0.5  # 0=合, 1=开

# 保存的槽位
slots = {}


def control_cb(model, data):
    """PD 控制到目标角度"""
    kp = 0.3
    for i in range(6):
        q = np.degrees(data.joint(f'J{i+1}').qpos[0])
        err = target[i] - q
        data.ctrl[i] = np.clip(kp * err, -3, 3)
    
    # 夹爪
    gL = np.interp(grip, [0, 1], [0, -25])
    gR = np.interp(grip, [0, 1], [0, 25])
    cL = np.degrees(data.joint('finger_L').qpos[0])
    cR = np.degrees(data.joint('finger_R').qpos[0])
    data.ctrl[6] = np.clip(0.25 * (gL - cL), -1, 1)
    data.ctrl[7] = np.clip(0.25 * (gR - cR), -1, 1)


def print_status():
    print(f"\n  当前角度: J1={target[0]:6.1f}  J2={target[1]:6.1f}  J3={target[2]:6.1f}  "
          f"J4={target[3]:6.1f}  J5={target[4]:6.1f}  J6={target[5]:6.1f}  "
          f"夹爪={grip:.0%}")


def input_thread():
    global target, grip
    
    time.sleep(0.5)
    print()
    print("=" * 60)
    print("🎮 终端控制台 - 调整机械臂角度")
    print("=" * 60)
    print()
    print("命令格式:")
    print("  j1 +10     -> J1 增加 10 度")
    print("  j2 -5      -> J2 减少 5 度")
    print("  j3 30      -> J3 直接设为 30 度")
    print("  grip 1     -> 夹爪完全打开")
    print("  grip 0     -> 夹爪完全闭合")
    print("  grip +0.2  -> 夹爪打开 20%")
    print()
    print("  save 1     -> 保存当前角度到槽位 1")
    print("  load 1     -> 加载槽位 1 的角度")
    print("  status     -> 显示当前角度")
    print("  help       -> 显示帮助")
    print("  quit       -> 退出")
    print()
    print("💡 目标：把夹爪移到蓝色杯子正上方")
    print("=" * 60)
    print_status()
    print()
    
    while True:
        try:
            cmd = input("指令 > ").strip().lower()
        except EOFError:
            break
        
        if not cmd:
            continue
        
        if cmd in ('quit', 'q', 'exit'):
            print("退出")
            break
        
        if cmd == 'help':
            print("""
命令列表:
  j1~j6 +/-度数  或  j1~j6 =度数   调整关节
  grip +/-值     或  grip =值     夹爪开合 (0~1)
  save N                          保存到槽位 N (1~9)
  load N                          加载槽位 N
  status                          显示当前角度
  quit                            退出
""")
            continue
        
        if cmd == 'status':
            print_status()
            print()
            continue
        
        parts = cmd.split()
        if len(parts) != 2:
            print("  ❌ 格式不对，输入 'help' 查看帮助")
            continue
        
        key, val = parts
        
        # 关节调整
        if key in (f'j{i}' for i in range(1, 7)):
            idx = int(key[1]) - 1
            try:
                if val.startswith('+') or val.startswith('-'):
                    target[idx] += float(val)
                elif val.startswith('='):
                    target[idx] = float(val[1:])
                else:
                    target[idx] = float(val)
                # 限制范围
                if idx == 0: target[idx] = np.clip(target[idx], -170, 170)
                elif idx == 1: target[idx] = np.clip(target[idx], -100, 100)
                elif idx == 2: target[idx] = np.clip(target[idx], -120, 60)
                elif idx == 3: target[idx] = np.clip(target[idx], -170, 170)
                elif idx == 4: target[idx] = np.clip(target[idx], -90, 90)
                elif idx == 5: target[idx] = np.clip(target[idx], -350, 350)
                print_status()
            except ValueError:
                print("  ❌ 数字不对")
        
        elif key == 'grip':
            try:
                if val.startswith('+') or val.startswith('-'):
                    grip += float(val)
                elif val.startswith('='):
                    grip = float(val[1:])
                else:
                    grip = float(val)
                grip = np.clip(grip, 0, 1)
                print_status()
            except ValueError:
                print("  ❌ 数字不对")
        
        elif key == 'save':
            try:
                n = int(val)
                slots[n] = (target.copy(), grip)
                print(f"  💾 已保存到槽位 {n}")
                print_status()
            except ValueError:
                print("  ❌ 槽位号不对")
        
        elif key == 'load':
            try:
                n = int(val)
                if n in slots:
                    target[:] = slots[n][0].copy()
                    grip = slots[n][1]
                    print(f"  📂 已加载槽位 {n}")
                    print_status()
                else:
                    print(f"  ❌ 槽位 {n} 是空的")
            except ValueError:
                print("  ❌ 槽位号不对")
        
        else:
            print(f"  ❌ 未知命令: {key}，输入 'help' 查看帮助")
        
        print()


def main():
    print("加载模型...")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    for _ in range(200):
        mujoco.mj_step(model, data)
    
    mujoco.set_mjcb_control(control_cb)
    
    t = threading.Thread(target=input_thread, daemon=True)
    t.start()
    
    print("打开 viewer...")
    print("（viewer 打开后，回到终端输入指令）")
    print()
    
    try:
        mujoco.viewer.launch(model, data)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
    
    print("\n结束")
    if slots:
        print("\n你保存的角度：")
        for n in sorted(slots.keys()):
            tg, gr = slots[n]
            print(f"  槽位{n}: [{', '.join(f'{x:.1f}' for x in tg)}]  grip={gr:.2f}")


if __name__ == "__main__":
    main()
