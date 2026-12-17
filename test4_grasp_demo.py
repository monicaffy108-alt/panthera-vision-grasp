"""
测试4：完整抓取演示（稳定版）
- 机械臂从待命位出发
- 移动到杯子上方 → 下降 → 抓取 → 抬起 → 搬到放置区 → 放下 → 返回
- 全部在控制回调里按时间驱动
"""
import mujoco
import mujoco.viewer
import numpy as np

XML = """
<mujoco model="grasp_demo">
  <compiler angle="degree"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  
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
    
    <!-- 物体：绿方块 -->
    <body name="green_box" pos="0.45 -0.15 0.05">
      <freejoint/>
      <geom type="box" size="0.045 0.045 0.035" rgba="0.2 0.8 0.3 0.95" mass="0.05"/>
    </body>
    
    <!-- 放置区 -->
    <body name="drop_zone" pos="0.25 -0.25 0.041">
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


# 机械臂参数
BASE_H = 0.1   # 肩关节高度
L1 = 0.34      # 大臂长度
L2 = 0.30      # 小臂长度

# 目标物体和放置点
OBJ_POS = np.array([0.5, 0.1, 0.09])   # 杯子位置
PLACE_POS = np.array([0.25, -0.25])     # 放置点


def ik(x, y, z):
    """逆运动学，返回 (J1,J2,J3,J5) 度数"""
    r = np.sqrt(x*x + y*y)
    h = z - BASE_H
    
    j1 = np.degrees(np.arctan2(y, x))
    
    d = np.sqrt(r*r + h*h)
    d = np.clip(d, abs(L1-L2)+0.01, L1+L2-0.01)
    
    cos_q = (L1*L1 + L2*L2 - d*d) / (2*L1*L2)
    cos_q = np.clip(cos_q, -1, 1)
    q = np.arccos(cos_q)  # 肘内角
    
    cos_a = (L1*L1 + d*d - L2*L2) / (2*L1*d)
    cos_a = np.clip(cos_a, -1, 1)
    a = np.arccos(cos_a)
    
    elev = np.arctan2(h, r)  # 目标仰角
    upper_elev = elev + a     # 大臂仰角
    
    j2 = np.degrees(upper_elev) - 90
    j3 = -(180 - np.degrees(q))
    j5 = -90 - j2 - j3
    
    return j1, j2, j3, j5


# 待命位
HOME = np.array([0, -35, 25, 0, -80, 0])

# 抓取流程关键帧：(时间点, 目标关节角, 夹爪开度0~1, 描述)
cup_pos = OBJ_POS

above = np.array([*ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.18)[:3], 0,
                   ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.18)[3], 0])
at_obj = np.array([*ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.015)[:3], 0,
                    ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.015)[3], 0])
lift = np.array([*ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.22)[:3], 0,
                  ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.22)[3], 0])
place_above = np.array([*ik(PLACE_POS[0], PLACE_POS[1], 0.25)[:3], 0,
                         ik(PLACE_POS[0], PLACE_POS[1], 0.25)[3], 0])
place_down = np.array([*ik(PLACE_POS[0], PLACE_POS[1], 0.08)[:3], 0,
                        ik(PLACE_POS[0], PLACE_POS[1], 0.08)[3], 0])

keyframes = [
    (0.0,   HOME,       0.4, '待命'),
    (1.5,   above,      0.4, '移动到杯子上方'),
    (2.2,   above,      1.0, '打开夹爪'),
    (3.4,   at_obj,     1.0, '下降'),
    (4.1,   at_obj,     0.0, '闭合夹爪（抓取）'),
    (5.0,   lift,       0.0, '抬起'),
    (6.5,   place_above,0.0, '移动到放置区'),
    (7.4,   place_down, 0.0, '下降放置'),
    (7.9,   place_down, 0.8, '释放'),
    (8.7,   place_above,0.8, '抬起'),
    (10.0,  HOME,       0.4, '返回待命位'),
    (12.0,  HOME,       0.4, '完成'),
]


def get_target(t):
    """根据时间 t 插值得到目标关节角和夹爪开度"""
    for i in range(len(keyframes) - 1):
        t0, j0, g0, _ = keyframes[i]
        t1, j1, g1, _ = keyframes[i+1]
        if t0 <= t < t1:
            alpha = (t - t0) / (t1 - t0)
            # 平滑插值
            alpha = 0.5 - 0.5 * np.cos(alpha * np.pi)
            j = j0 + (j1 - j0) * alpha
            g = g0 + (g1 - g0) * alpha
            return j, g
    return keyframes[-1][1], keyframes[-1][2]


t_total = 0.0

def control_cb(model, data):
    global t_total
    
    t = t_total
    t_total += model.opt.timestep
    
    # 循环播放
    cycle_t = t % keyframes[-1][0]
    
    target_j, target_grip = get_target(cycle_t)
    
    # PD 控制 6 个关节（调低增益，更稳定）
    kp = 0.35
    kd = 0.05
    for i in range(6):
        q = np.degrees(data.joint(f'J{i+1}').qpos[0])
        qd = np.degrees(data.joint(f'J{i+1}').qvel[0])
        err = target_j[i] - q
        data.ctrl[i] = np.clip(kp * err - kd * qd, -3, 3)
    
    # 夹爪控制
    grip_L_target = np.interp(target_grip, [0, 1], [0, -30])
    grip_R_target = np.interp(target_grip, [0, 1], [0, 30])
    
    cur_L = np.degrees(data.joint('finger_L').qpos[0])
    cur_R = np.degrees(data.joint('finger_R').qpos[0])
    
    data.ctrl[6] = np.clip(0.3 * (grip_L_target - cur_L), -1, 1)
    data.ctrl[7] = np.clip(0.3 * (grip_R_target - cur_R), -1, 1)
    
    # 每秒打印一次状态
    if int(t) != int(t - model.opt.timestep):
        # 找当前阶段
        for i, (kt, _, _, name) in enumerate(keyframes):
            if cycle_t < kt:
                stage = keyframes[max(0, i-1)][3]
                break
        else:
            stage = '完成'
        print(f"  t={t:5.1f}s | 阶段: {stage}")


def main():
    print("=" * 50)
    print("🤖 机械臂抓取仿真演示")
    print("=" * 50)
    print()
    print("流程：待命 → 移动到杯子 → 抓取 → 搬到放置区 → 放下 → 返回")
    print("循环播放，按 ESC 退出")
    print()
    
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    # 先稳定一下
    for _ in range(200):
        mujoco.mj_step(model, data)
    
    mujoco.set_mjcb_control(control_cb)
    
    try:
        mujoco.viewer.launch(model, data, title="Grasp Demo")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
    
    print("\n结束")


if __name__ == "__main__":
    main()
