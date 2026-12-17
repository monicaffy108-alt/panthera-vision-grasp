"""
测试3：机械臂 + motor 驱动 + 简单摆动
确认 PD 控制和 motor actuator 能正常工作
"""
import mujoco
import mujoco.viewer
import numpy as np

XML = """
<mujoco model="arm_test">
  <compiler angle="degree"/>
  <option timestep="0.01"/>
  
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.9 0.9 0.9"/>
  </visual>
  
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
        <joint name="J1" type="hinge" axis="0 0 1" range="-180 180" damping="0.5"/>
        <geom type="cylinder" size="0.05 0.06" rgba="0.4 0.4 0.5 1"/>
        
        <body name="link2" pos="0 0 0.06">
          <joint name="J2" type="hinge" axis="0 1 0" range="-110 110" damping="0.5"/>
          <geom type="box" size="0.05 0.05 0.18" pos="0 0 0.18" rgba="0.65 0.4 0.85 1"/>
          
          <body name="link3" pos="0 0 0.36">
            <joint name="J3" type="hinge" axis="0 1 0" range="-130 70" damping="0.5"/>
            <geom type="box" size="0.04 0.04 0.17" pos="0 0 0.17" rgba="0.4 0.6 0.95 1"/>
            
            <body name="link4" pos="0 0 0.34">
              <joint name="J4" type="hinge" axis="0 0 1" range="-180 180" damping="0.3"/>
              <geom type="cylinder" size="0.03 0.035" rgba="0.45 0.45 0.55 1"/>
              
              <body name="link5" pos="0 0 0.035">
                <joint name="J5" type="hinge" axis="0 1 0" range="-100 100" damping="0.3"/>
                <geom type="box" size="0.035 0.035 0.06" pos="0 0 0.06" rgba="0.6 0.5 0.75 1"/>
                
                <body name="link6" pos="0 0 0.12">
                  <joint name="J6" type="hinge" axis="0 0 1" range="-360 360" damping="0.2"/>
                  <geom type="cylinder" size="0.025 0.02" rgba="0.4 0.4 0.5 1"/>
                  
                  <!-- 夹爪 -->
                  <body name="gripper" pos="0 0 0.02">
                    <geom type="box" size="0.05 0.03 0.025" rgba="0.3 0.3 0.35 1"/>
                    
                    <body name="finger_L" pos="0.025 0 0.025">
                      <joint name="finger_L" type="hinge" axis="0 1 0" range="-40 10" damping="0.2"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                    </body>
                    
                    <body name="finger_R" pos="-0.025 0 0.025">
                      <joint name="finger_R" type="hinge" axis="0 1 0" range="-10 40" damping="0.2"/>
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
    <body name="cup" pos="0.5 0.12 0.09">
      <freejoint/>
      <geom type="cylinder" size="0.035 0.06" rgba="0.15 0.45 0.95 0.95" mass="0.08"/>
    </body>
    <body name="red_box" pos="0.55 -0.1 0.05">
      <freejoint/>
      <geom type="box" size="0.04 0.04 0.04" rgba="0.9 0.15 0.15 0.95" mass="0.06"/>
    </body>
  </worldbody>
  
  <!-- 驱动器：motor 类型 -->
  <actuator>
    <motor name="m1" joint="J1" gear="50" ctrllimited="true" ctrlrange="-5 5"/>
    <motor name="m2" joint="J2" gear="50" ctrllimited="true" ctrlrange="-5 5"/>
    <motor name="m3" joint="J3" gear="50" ctrllimited="true" ctrlrange="-5 5"/>
    <motor name="m4" joint="J4" gear="10" ctrllimited="true" ctrlrange="-2 2"/>
    <motor name="m5" joint="J5" gear="10" ctrllimited="true" ctrlrange="-2 2"/>
    <motor name="m6" joint="J6" gear="5" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="mg_L" joint="finger_L" gear="5" ctrllimited="true" ctrlrange="-2 2"/>
    <motor name="mg_R" joint="finger_R" gear="5" ctrllimited="true" ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""


# 目标角度（度）
target_deg = np.array([0, -30, 30, 0, -90, 0])

t_global = 0.0


def control_cb(model, data):
    global t_global
    
    t = t_global
    t_global += model.opt.timestep
    
    # 让 J1 左右摆动
    j1_target = 30 * np.sin(t * 0.5)
    # J2 上下
    j2_target = -30 + 15 * np.sin(t * 0.3)
    # J3
    j3_target = 30 + 10 * np.sin(t * 0.4)
    # J5 保持末端水平朝下
    j5_target = -90 - j2_target - j3_target
    
    targets = np.array([j1_target, j2_target, j3_target, 0, j5_target, 0])
    
    # PD 控制
    for i in range(6):
        q_deg = np.degrees(data.joint(f'J{i+1}').qpos[0])
        err = targets[i] - q_deg
        data.ctrl[i] = np.clip(0.8 * err, -5, 5)
    
    # 夹爪张合
    grip = 0.5 + 0.5 * np.sin(t * 1.0)  # 0~1 之间变化
    grip_L_target = np.interp(grip, [0, 1], [0, -30])
    grip_R_target = np.interp(grip, [0, 1], [0, 30])
    
    cur_L = np.degrees(data.joint('finger_L').qpos[0])
    cur_R = np.degrees(data.joint('finger_R').qpos[0])
    
    data.ctrl[6] = np.clip(0.5 * (grip_L_target - cur_L), -2, 2)
    data.ctrl[7] = np.clip(0.5 * (grip_R_target - cur_R), -2, 2)


def main():
    print("加载模型...")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    print(f"  关节: {model.njnt}, 驱动器: {model.nu}")
    
    print("\n启动 viewer...")
    print("机械臂应该会左右摆动 + 夹爪开合")
    print("ESC 退出")
    print()
    
    mujoco.set_mjcb_control(control_cb)
    
    try:
        mujoco.viewer.launch(model, data)
        print("正常退出")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
