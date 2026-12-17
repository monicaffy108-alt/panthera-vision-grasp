"""
测试6：键盘手动控制机械臂关节
用键盘调整每个关节，找到正确的抓取位置

操作：
  Q/A = J1 底座左右旋转
  W/S = J2 大臂上下
  E/D = J3 小臂上下
  R/F = J4 腕旋转
  T/G = J5 腕俯仰
  Y/H = J6 末端旋转
  
  空格 = 打印当前关节角度
  1~5 = 保存当前角度到槽位 1~5
  F1~F5 = 读取槽位 1~5 的角度
"""
import mujoco
import mujoco.viewer
import numpy as np
import sys

XML = """
<mujoco model="arm_manual">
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
                  
                  <!-- 末端标记 -->
                  <site name="ee" pos="0 0 0.1" size="0.008" rgba="1 1 0 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    
    <!-- 物体：杯子 -->
    <body name="cup" pos="0.5 0.1 0.09">
      <freejoint/>
      <geom type="cylinder" size="0.03 0.06" rgba="0.2 0.5 1 0.95" mass="0.06"/>
    </body>
    
    <!-- 物体：红方块 -->
    <body name="red_box" pos="0.55 -0.1 0.05">
      <freejoint/>
      <geom type="box" size="0.04 0.04 0.04" rgba="0.9 0.2 0.2 0.95" mass="0.05"/>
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


# 目标角度（度）
target_deg = np.array([0, -30, 30, 0, -60, 0])
grip_open = 0.5  # 0=闭合, 1=打开

# 保存的角度槽位
slots = [None] * 10

# 按键状态
keys_pressed = set()


def control_cb(model, data):
    global target_deg, grip_open
    
    # 处理按键（持续按住微调）
    step = 1.0  # 每帧调整的角度（度）
    
    if 81 in keys_pressed: target_deg[0] += step  # Q
    if 65 in keys_pressed: target_deg[0] -= step  # A
    if 87 in keys_pressed: target_deg[1] += step  # W
    if 83 in keys_pressed: target_deg[1] -= step  # S
    if 69 in keys_pressed: target_deg[2] += step  # E
    if 68 in keys_pressed: target_deg[2] -= step  # D
    if 82 in keys_pressed: target_deg[3] += step  # R
    if 70 in keys_pressed: target_deg[3] -= step  # F
    if 84 in keys_pressed: target_deg[4] += step  # T
    if 71 in keys_pressed: target_deg[4] -= step  # G
    if 89 in keys_pressed: target_deg[5] += step  # Y
    if 72 in keys_pressed: target_deg[5] -= step  # H
    
    # 夹爪：[ = 打开, ] = 闭合
    if 91 in keys_pressed: grip_open = min(1, grip_open + 0.02)  # [
    if 93 in keys_pressed: grip_open = max(0, grip_open - 0.02)  # ]
    
    # 限制范围
    target_deg[0] = np.clip(target_deg[0], -170, 170)
    target_deg[1] = np.clip(target_deg[1], -100, 100)
    target_deg[2] = np.clip(target_deg[2], -120, 60)
    target_deg[3] = np.clip(target_deg[3], -170, 170)
    target_deg[4] = np.clip(target_deg[4], -90, 90)
    target_deg[5] = np.clip(target_deg[5], -350, 350)
    
    # PD 控制
    kp = 0.4
    for i in range(6):
        q = np.degrees(data.joint(f'J{i+1}').qpos[0])
        err = target_deg[i] - q
        data.ctrl[i] = np.clip(kp * err, -3, 3)
    
    # 夹爪
    grip_L_target = np.interp(grip_open, [0, 1], [0, -30])
    grip_R_target = np.interp(grip_open, [0, 1], [0, 30])
    cur_L = np.degrees(data.joint('finger_L').qpos[0])
    cur_R = np.degrees(data.joint('finger_R').qpos[0])
    data.ctrl[6] = np.clip(0.3 * (grip_L_target - cur_L), -1, 1)
    data.ctrl[7] = np.clip(0.3 * (grip_R_target - cur_R), -1, 1)


def key_cb(key):
    """按键按下/释放"""
    # 2 是按下，3 是释放... 不对，MuJoCo 的 key callback 直接给 keycode
    # 我们用全局集合管理按住的键
    if key not in keys_pressed:
        keys_pressed.add(key)
        # 单次触发的按键
        # 空格 = 打印状态
        if key == 32:
            ee_id = mujoco.mj_name2id(model_ref, mujoco.mjtObj.mjOBJ_SITE, 'ee')
            ee_pos = data_ref.site_xpos[ee_id]
            print()
            print("=" * 50)
            print("当前状态:")
            print(f"  J1={target_deg[0]:6.1f}°  J2={target_deg[1]:6.1f}°  J3={target_deg[2]:6.1f}°")
            print(f"  J4={target_deg[3]:6.1f}°  J5={target_deg[4]:6.1f}°  J6={target_deg[5]:6.1f}°")
            print(f"  夹爪: {grip_open:.0%}")
            print(f"  末端位置: x={ee_pos[0]:.3f}  y={ee_pos[1]:.3f}  z={ee_pos[2]:.3f}")
            print("=" * 50)
            print()
        # 数字键 1-5 = 保存
        if 49 <= key <= 53:
            idx = key - 49
            slots[idx] = target_deg.copy()
            print(f"  💾 保存到槽位 {idx+1}")
    else:
        keys_pressed.discard(key)
    
    return 0


# 引用（在回调里用）
model_ref = None
data_ref = None


def main():
    global model_ref, data_ref
    
    print("=" * 60)
    print("⌨️  手动控制机械臂")
    print("=" * 60)
    print()
    print("控制方式（viewer 窗口必须是激活状态）:")
    print("  Q/A = J1 左右旋转")
    print("  W/S = J2 大臂上下")
    print("  E/D = J3 小臂上下")
    print("  R/F = J4 腕旋转")
    print("  T/G = J5 腕俯仰")
    print("  Y/H = J6 末端旋转")
    print("  [ / ] = 夹爪 开/合")
    print()
    print("空格 = 打印当前关节角度和末端位置")
    print("1~5 = 保存当前角度到槽位")
    print("ESC = 退出")
    print()
    print("💡 任务：把机械臂末端移到蓝色杯子正上方，")
    print("   然后按空格记录角度，发给我")
    print("=" * 60)
    print()
    
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    model_ref = model
    data_ref = data
    
    # 初始化
    for _ in range(200):
        mujoco.mj_step(model, data)
    
    mujoco.set_mjcb_control(control_cb)
    mujoco.set_mjcb_key(key_cb)
    
    try:
        mujoco.viewer.launch(model, data)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
        mujoco.set_mjcb_key(None)
    
    print("\n结束")
    print("\n你保存的角度:")
    for i, s in enumerate(slots):
        if s is not None:
            print(f"  槽位{i+1}: [{', '.join(f'{x:.1f}' for x in s)}]")


if __name__ == "__main__":
    main()
