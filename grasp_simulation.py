"""
机械臂抓取仿真 v2
- 6 轴机械臂 + 双指夹爪 + 5 个桌面物体
- 在终端输入数字 + 回车 触发抓取
- 打开 viewer 看实时 3D 动画
"""
import mujoco
import mujoco.viewer
import numpy as np
import threading
import sys
import time


SCENE_XML = """
<mujoco model="grasp_sim">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.9 0.9 0.9" specular="0.2 0.2 0.2"/>
  </visual>
  
  <default>
    <geom contype="1" conaffinity="1" condim="3" friction="0.8 0.1 0.1" solimp="0.9 0.95 0.01" solref="0.02 1"/>
    <joint damping="0.5"/>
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
                      <joint name="finger_L" type="hinge" axis="0 1 0" range="-40 10" damping="0.2"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                      <geom type="box" size="0.006 0.025 0.01" pos="-0.005 0 0.115" rgba="0.9 0.2 0.2 0.8"/>
                    </body>
                    
                    <body name="finger_R" pos="-0.025 0 0.025">
                      <joint name="finger_R" type="hinge" axis="0 1 0" range="-10 40" damping="0.2"/>
                      <geom type="box" size="0.008 0.025 0.06" pos="0 0 0.06" rgba="0.75 0.75 0.8 1"/>
                      <geom type="box" size="0.006 0.025 0.01" pos="0.005 0 0.115" rgba="0.9 0.2 0.2 0.8"/>
                    </body>
                    
                    <site name="ee" pos="0 0 0.14" size="0.005" rgba="1 1 0 0.8"/>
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
    
    <body name="green_box" pos="0.45 -0.15 0.05">
      <freejoint/>
      <geom type="box" size="0.045 0.045 0.035" rgba="0.15 0.8 0.3 0.95" mass="0.05"/>
    </body>
    
    <body name="orange_ball" pos="0.6 0 0.04">
      <freejoint/>
      <geom type="sphere" size="0.035" rgba="1 0.55 0.1 0.95" mass="0.04"/>
    </body>
    
    <body name="purple_bottle" pos="0.4 0.18 0.1">
      <freejoint/>
      <geom type="cylinder" size="0.025 0.07" rgba="0.6 0.2 0.7 0.95" mass="0.07"/>
    </body>
    
    <!-- 放置区 -->
    <body name="drop_zone" pos="0.25 -0.3 0.041">
      <geom type="cylinder" size="0.08 0.001" rgba="1 1 0.2 0.5" contype="0" conaffinity="0"/>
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


OBJECTS = {
    '1': ('cup', '蓝色杯子'),
    '2': ('red_box', '红色方块'),
    '3': ('green_box', '绿色方块'),
    '4': ('orange_ball', '橙色小球'),
    '5': ('purple_bottle', '紫色瓶子'),
}

PLACE_POS = (0.25, -0.3)  # 放置点坐标


class S:
    IDLE = 0
    MOVE_ABOVE = 1
    OPEN_GRIP = 2
    MOVE_DOWN = 3
    CLOSE_GRIP = 4
    LIFT_UP = 5
    MOVE_PLACE = 6
    LOWER = 7
    RELEASE = 8
    GO_HOME = 9
    DONE = 10


STATE_NAMES = {
    S.IDLE: '待命',
    S.MOVE_ABOVE: '移动到物体上方',
    S.OPEN_GRIP: '打开夹爪',
    S.MOVE_DOWN: '下降',
    S.CLOSE_GRIP: '闭合夹爪',
    S.LIFT_UP: '抬起',
    S.MOVE_PLACE: '移动到放置区',
    S.LOWER: '下降放置',
    S.RELEASE: '释放物体',
    S.GO_HOME: '返回待命位',
    S.DONE: '完成 ✓',
}


class GraspSim:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        
        self.state = S.IDLE
        self.t_state = 0
        self.target_obj = 'cup'
        
        # 待命位
        self.home_deg = np.array([0, -35, 25, 0, -80, 0])
        self.target_deg = self.home_deg.copy()
        self.grip_target = 0.4  # 0=闭合, 1=打开
        
        # 稳定一下
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
    
    def ik(self, x, y, z):
        """逆运动学：目标(x,y,z) -> (J1,J2,J3,J5)度"""
        base_h = 0.1   # 肩关节高度
        L1 = 0.34      # 大臂长度
        L2 = 0.30      # 小臂长度
        
        r = np.sqrt(x*x + y*y)
        h = z - base_h
        
        j1 = np.degrees(np.arctan2(y, x))
        
        d = np.sqrt(r*r + h*h)
        d = np.clip(d, abs(L1-L2)+0.01, L1+L2-0.01)
        
        # 肘部角度（内角）
        cos_elbow = (L1*L1 + L2*L2 - d*d) / (2*L1*L2)
        cos_elbow = np.clip(cos_elbow, -1, 1)
        elbow_inner = np.arccos(cos_elbow)
        
        # 大臂与目标连线的夹角
        cos_a = (L1*L1 + d*d - L2*L2) / (2*L1*d)
        cos_a = np.clip(cos_a, -1, 1)
        ang_a = np.arccos(cos_a)
        
        # 目标相对于肩关节的仰角（从水平面往上算）
        elev = np.arctan2(h, r)
        
        # 大臂仰角（肘部向下解）
        upper_elev = elev + ang_a
        
        # J2: 0=竖直向上，负=向前弯
        # upper_elev=90度(竖直向上) -> J2=0
        # upper_elev=0度(水平向前) -> J2=-90
        j2 = np.degrees(upper_elev) - 90
        
        # J3: 小臂相对于大臂
        # 伸直时 elbow_inner=180度 -> J3=0
        # 弯曲时 elbow_inner<180 -> J3 为负
        j3 = -(180 - np.degrees(elbow_inner))
        
        # J5: 手腕，让夹爪朝下
        # J2 + J3 + J5 = -90 （夹爪竖直向下）
        j5 = -90 - j2 - j3
        
        return j1, j2, j3, j5
    
    def get_obj_pos(self, name):
        oid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[oid].copy()
    
    def start_grasp(self, obj_name):
        if self.state not in (S.IDLE, S.DONE):
            print(f"  ⚠️  正在执行中，请稍候...")
            return
        self.target_obj = obj_name
        self.state = S.MOVE_ABOVE
        self.t_state = self.data.time
    
    def go_home(self):
        self.state = S.IDLE
    
    def update(self):
        """每步仿真调用"""
        t = self.data.time
        dt_in_state = t - self.t_state
        
        # ===== PD 控制 =====
        # 读取当前关节角
        q = np.array([self.data.joint(f'J{i+1}').qpos[0] for i in range(6)])
        q_deg = np.degrees(q)
        
        err = self.target_deg - q_deg
        kp = 0.6
        for i in range(6):
            self.data.ctrl[i] = np.clip(kp * err[i], -3, 3)
        
        # 夹爪控制
        # L: range -40~10, 越负越张开
        # R: range -10~40, 越正越张开
        grip_L_target = np.interp(self.grip_target, [0, 1], [-3, -35])
        grip_R_target = np.interp(self.grip_target, [0, 1], [3, 35])
        
        cur_L = np.degrees(self.data.joint('finger_L').qpos[0])
        cur_R = np.degrees(self.data.joint('finger_R').qpos[0])
        
        self.data.ctrl[6] = np.clip(0.4 * (grip_L_target - cur_L), -1, 1)
        self.data.ctrl[7] = np.clip(0.4 * (grip_R_target - cur_R), -1, 1)
        
        # ===== 状态机 =====
        if self.state == S.IDLE:
            self.target_deg = self.home_deg.copy()
            self.grip_target = 0.4
        
        elif self.state == S.MOVE_ABOVE:
            op = self.get_obj_pos(self.target_obj)
            j1, j2, j3, j5 = self.ik(op[0], op[1], op[2] + 0.18)
            self.target_deg = np.array([j1, j2, j3, 0, j5, 0])
            if dt_in_state > 1.5:
                self.state = S.OPEN_GRIP
                self.t_state = t
        
        elif self.state == S.OPEN_GRIP:
            self.grip_target = 1.0
            if dt_in_state > 0.5:
                self.state = S.MOVE_DOWN
                self.t_state = t
        
        elif self.state == S.MOVE_DOWN:
            op = self.get_obj_pos(self.target_obj)
            j1, j2, j3, j5 = self.ik(op[0], op[1], op[2] + 0.02)
            self.target_deg = np.array([j1, j2, j3, 0, j5, 0])
            if dt_in_state > 1.2:
                self.state = S.CLOSE_GRIP
                self.t_state = t
        
        elif self.state == S.CLOSE_GRIP:
            self.grip_target = 0.0
            if dt_in_state > 0.7:
                self.state = S.LIFT_UP
                self.t_state = t
        
        elif self.state == S.LIFT_UP:
            op = self.get_obj_pos(self.target_obj)
            j1, j2, j3, j5 = self.ik(op[0], op[1], op[2] + 0.22)
            self.target_deg = np.array([j1, j2, j3, 0, j5, 0])
            if dt_in_state > 0.9:
                self.state = S.MOVE_PLACE
                self.t_state = t
        
        elif self.state == S.MOVE_PLACE:
            px, py = PLACE_POS
            j1, j2, j3, j5 = self.ik(px, py, 0.25)
            self.target_deg = np.array([j1, j2, j3, 0, j5, 0])
            if dt_in_state > 1.5:
                self.state = S.LOWER
                self.t_state = t
        
        elif self.state == S.LOWER:
            px, py = PLACE_POS
            j1, j2, j3, j5 = self.ik(px, py, 0.08)
            self.target_deg = np.array([j1, j2, j3, 0, j5, 0])
            if dt_in_state > 0.9:
                self.state = S.RELEASE
                self.t_state = t
        
        elif self.state == S.RELEASE:
            self.grip_target = 0.8
            if dt_in_state > 0.5:
                self.state = S.GO_HOME
                self.t_state = t
        
        elif self.state == S.GO_HOME:
            self.target_deg = self.home_deg.copy()
            self.grip_target = 0.4
            if dt_in_state > 1.5:
                self.state = S.DONE
        
        elif self.state == S.DONE:
            self.target_deg = self.home_deg.copy()
            self.grip_target = 0.4


def print_menu():
    print()
    print("=" * 50)
    print("🤖 机械臂抓取仿真控制台")
    print("=" * 50)
    print("输入数字 + 回车 来抓取物体：")
    for k, (_, name) in OBJECTS.items():
        print(f"  {k} = {name}")
    print("  h = 返回待命位")
    print("  q = 退出")
    print("=" * 50)
    print()


def input_thread(sim):
    """后台线程：等待用户输入"""
    time.sleep(0.5)  # 等 viewer 先起来
    print_menu()
    
    while True:
        try:
            cmd = input("请输入指令 > ").strip().lower()
        except EOFError:
            break
        
        if not cmd:
            continue
        
        if cmd == 'q':
            print("退出中...")
            break
        elif cmd == 'h':
            sim.go_home()
            print(f"  → 返回待命位")
        elif cmd in OBJECTS:
            obj_id, obj_name = OBJECTS[cmd]
            sim.start_grasp(obj_id)
            print(f"  → 开始抓取 {obj_name}")
        else:
            print(f"  未知指令: {cmd}，输入 1-5 抓取物体，q 退出")


def main():
    sim = GraspSim()
    
    # 控制回调
    def control_cb(m, d):
        sim.update()
    
    mujoco.set_mjcb_control(control_cb)
    
    # 启动输入线程
    t = threading.Thread(target=input_thread, args=(sim,), daemon=True)
    t.start()
    
    print("🎬 正在打开 viewer...")
    print("   （viewer 打开后，回到终端输入指令）")
    print()
    
    try:
        mujoco.viewer.launch(sim.model, sim.data, title="Grasp Simulation")
    except Exception as e:
        print(f"Viewer 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mujoco.set_mjcb_control(None)
    
    print("\n👋 仿真结束")


if __name__ == "__main__":
    main()
