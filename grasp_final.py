"""
最简稳定版抓取演示
基于 test3（已经能跑的版本）扩展
机械臂做一个抓取动作循环，不需要任何输入
"""
import mujoco
import mujoco.viewer
import numpy as np

XML = """
<mujoco model="grasp_simple">
  <compiler angle="degree"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.9 0.9 0.9" specular="0.2 0.2 0.2"/>
  </visual>
  
  <default>
    <geom contype="1" conaffinity="1" condim="3" friction="0.8 0.1 0.1" solimp="0.9 0.95 0.01" solref="0.02 1"/>
    <joint damping="1"/>
  </default>
  
  <worldbody>
    <light pos="0.6 -0.8 1.2" dir="-0.5 0.7 -0.9"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.75 0.78 0.72 1"/>
    
    <!-- 桌面 -->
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
                      <geom type="box" size="0.006 0.025 0.01" pos="-0.005 0 0.115" rgba="0.9 0.3 0.3 0.8"/>
                    </body>
                    
                    <body name="finger_R" pos="-0.025 0 0.025">
                      <joint name="finger_R" type="hinge" axis="0 1 0" range="-10 40" damping="0.5"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                      <geom type="box" size="0.006 0.025 0.01" pos="0.005 0 0.115" rgba="0.9 0.3 0.3 0.8"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    
    <!-- 物体：蓝色杯子 -->
    <body name="cup" pos="0.5 0.05 0.09">
      <freejoint/>
      <geom type="cylinder" size="0.03 0.06" rgba="0.2 0.5 1 0.95" mass="0.05"/>
    </body>
    
    <!-- 放置区标记 -->
    <body name="drop_zone" pos="0.3 -0.2 0.041">
      <geom type="cylinder" size="0.07 0.001" rgba="1 1 0.2 0.6" contype="0" conaffinity="0"/>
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


# 关键帧：用关节角度直接定义（不用 IK，手工调的）
# 格式: (持续时间秒, J1, J2, J3, J4, J5, J6, 夹爪开度0~1, 描述)
# 注意：这些角度是估计的，运行后可能需要微调
keyframes = [
    # 待命位
    (1.5,   0,   -35,  25,   0,  -80,   0,  0.4, '待命'),
    # 移动到杯子上方
    (2.0,   6,   -55,  40,   0,  -75,   0,  0.4, '移动到杯子上方'),
    # 打开夹爪
    (0.5,   6,   -55,  40,   0,  -75,   0,  1.0, '打开夹爪'),
    # 下降（靠近杯子）
    (1.5,   6,   -45,  25,   0,  -70,   0,  1.0, '下降'),
    # 闭合夹爪
    (0.6,   6,   -45,  25,   0,  -70,   0,  0.0, '闭合夹爪'),
    # 抬起
    (1.0,   6,   -65,  55,   0,  -80,   0,  0.0, '抬起'),
    # 移动到放置区
    (2.0, -30,   -55,  40,   0,  -75,   0,  0.0, '移动到放置区'),
    # 下降
    (1.0, -30,   -45,  25,   0,  -70,   0,  0.0, '下降放置'),
    # 释放
    (0.5, -30,   -45,  25,   0,  -70,   0,  0.8, '释放物体'),
    # 抬起
    (0.8, -30,   -65,  55,   0,  -80,   0,  0.8, '抬起'),
    # 返回待命位
    (1.5,   0,   -35,  25,   0,  -80,   0,  0.4, '返回待命'),
    # 停顿
    (0.5,   0,   -35,  25,   0,  -80,   0,  0.4, '完成'),
]


t_global = 0.0
current_stage = 0


def lerp(a, b, t):
    """线性插值"""
    return a + (b - a) * t


def smoothstep(t):
    """平滑插值"""
    return 0.5 - 0.5 * np.cos(t * np.pi)


def control_cb(model, data):
    global t_global, current_stage
    
    dt = model.opt.timestep
    t = t_global
    t_global += dt
    
    # 计算总周期
    total_time = sum(kf[0] for kf in keyframes)
    cycle_t = t % total_time
    
    # 找到当前在哪两个关键帧之间
    acc = 0
    for i in range(len(keyframes) - 1):
        if acc <= cycle_t < acc + keyframes[i][0]:
            # 在第 i 帧到第 i+1 帧之间
            local_t = (cycle_t - acc) / keyframes[i][0]
            local_t = smoothstep(local_t)
            
            j0 = lerp(keyframes[i][1], keyframes[i+1][1], local_t)
            j1 = lerp(keyframes[i][2], keyframes[i+1][2], local_t)
            j2 = lerp(keyframes[i][3], keyframes[i+1][3], local_t)
            j3 = lerp(keyframes[i][4], keyframes[i+1][4], local_t)
            j4 = lerp(keyframes[i][5], keyframes[i+1][5], local_t)
            j5 = lerp(keyframes[i][6], keyframes[i+1][6], local_t)
            grip = lerp(keyframes[i][7], keyframes[i+1][7], local_t)
            
            targets = np.array([j0, j1, j2, j3, j4, j5])
            
            # 打印阶段变化
            if i != current_stage:
                current_stage = i
                print(f"  [{i:2d}] {keyframes[i][8]}")
            
            break
        acc += keyframes[i][0]
    else:
        targets = np.array(keyframes[-1][1:7])
        grip = keyframes[-1][7]
    
    # PD 控制（温和一点，避免振荡）
    kp = 0.25
    for i in range(6):
        q = np.degrees(data.joint(f'J{i+1}').qpos[0])
        err = targets[i] - q
        data.ctrl[i] = np.clip(kp * err, -2.5, 2.5)
    
    # 夹爪控制
    grip_L_target = np.interp(grip, [0, 1], [0, -25])
    grip_R_target = np.interp(grip, [0, 1], [0, 25])
    cur_L = np.degrees(data.joint('finger_L').qpos[0])
    cur_R = np.degrees(data.joint('finger_R').qpos[0])
    data.ctrl[6] = np.clip(0.25 * (grip_L_target - cur_L), -1, 1)
    data.ctrl[7] = np.clip(0.25 * (grip_R_target - cur_R), -1, 1)


def main():
    print("=" * 50)
    print("🤖 机械臂抓取演示（循环播放）")
    print("=" * 50)
    print()
    print("流程：待命 → 移动 → 抓取 → 搬运 → 放下 → 返回")
    print("按 ESC 退出")
    print()
    
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    # 稳定初始化
    for _ in range(200):
        mujoco.mj_step(model, data)
    
    mujoco.set_mjcb_control(control_cb)
    
    try:
        mujoco.viewer.launch(model, data)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
    
    print("\n结束")


if __name__ == "__main__":
    main()
