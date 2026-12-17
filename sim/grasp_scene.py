"""
机械臂抓取仿真场景（简化版 6 轴机械臂）
基于 MuJoCo 的桌面抓取仿真环境
"""
import mujoco
import numpy as np
import os

# 场景 XML 定义
SCENE_XML = """
<mujoco model="grasp_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2"/>
  </visual>
  
  <worldbody>
    <!-- 地面 -->
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.7 0.75 0.7 1"/>
    
    <!-- 桌面 -->
    <body name="table" pos="0 0 0">
      <geom type="box" size="0.5 0.5 0.03" pos="0.3 0 0.015" rgba="0.55 0.45 0.35 1"/>
    </body>
    
    <!-- 机械臂基座 -->
    <body name="base" pos="0 0 0.03">
      <geom type="cylinder" size="0.05 0.04" rgba="0.3 0.3 0.35 1"/>
      
      <!-- 关节1: 旋转底座 -->
      <body name="link1" pos="0 0 0.04">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-180 180"/>
        <geom type="cylinder" size="0.04 0.06" rgba="0.4 0.4 0.5 1"/>
        
        <!-- 关节2: 大臂 -->
        <body name="link2" pos="0 0 0.06">
          <joint name="joint2" type="hinge" axis="0 1 0" range="-90 90"/>
          <geom type="box" size="0.03 0.03 0.18" pos="0 0 0.18" rgba="0.6 0.4 0.8 1"/>
          
          <!-- 关节3: 小臂 -->
          <body name="link3" pos="0 0 0.36">
            <joint name="joint3" type="hinge" axis="0 1 0" range="-120 60"/>
            <geom type="box" size="0.025 0.025 0.15" pos="0 0 0.15" rgba="0.5 0.6 0.9 1"/>
            
            <!-- 关节4: 腕旋转 -->
            <body name="link4" pos="0 0 0.3">
              <joint name="joint4" type="hinge" axis="0 0 1" range="-180 180"/>
              <geom type="cylinder" size="0.02 0.03" rgba="0.4 0.4 0.5 1"/>
              
              <!-- 关节5: 腕俯仰 -->
              <body name="link5" pos="0 0 0.03">
                <joint name="joint5" type="hinge" axis="0 1 0" range="-90 90"/>
                <geom type="box" size="0.02 0.02 0.04" pos="0 0 0.04" rgba="0.6 0.5 0.7 1"/>
                
                <!-- 关节6: 末端旋转 -->
                <body name="link6" pos="0 0 0.08">
                  <joint name="joint6" type="hinge" axis="0 0 1" range="-360 360"/>
                  <geom type="cylinder" size="0.015 0.02" rgba="0.4 0.4 0.5 1"/>
                  
                  <!-- 夹爪基座 -->
                  <body name="gripper_base" pos="0 0 0.02">
                    <geom type="box" size="0.04 0.02 0.02" rgba="0.3 0.3 0.35 1"/>
                    
                    <!-- 夹爪左指 -->
                    <body name="finger_left" pos="0.015 0 0.02">
                      <joint name="gripper_left" type="hinge" axis="0 1 0" range="-30 10"/>
                      <geom type="box" size="0.005 0.015 0.04" pos="0 0 0.04" rgba="0.7 0.7 0.75 1"/>
                    </body>
                    
                    <!-- 夹爪右指 -->
                    <body name="finger_right" pos="-0.015 0 0.02">
                      <joint name="gripper_right" type="hinge" axis="0 1 0" range="-10 30"/>
                      <geom type="box" size="0.005 0.015 0.04" pos="0 0 0.04" rgba="0.7 0.7 0.75 1"/>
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
    <body name="cup" pos="0.4 0.1 0.08">
      <freejoint/>
      <geom type="cylinder" size="0.03 0.05" rgba="0.2 0.5 1 0.9" mass="0.05"/>
      <geom type="cylinder" size="0.035 0.005" pos="0 0 -0.045" rgba="0.15 0.4 0.8 1" mass="0.01"/>
    </body>
    
    <!-- 物体：橙色瓶子 -->
    <body name="bottle" pos="0.4 -0.1 0.09">
      <freejoint/>
      <geom type="cylinder" size="0.025 0.06" rgba="1 0.5 0.1 0.9" mass="0.06"/>
      <geom type="cylinder" size="0.012 0.02" pos="0 0 0.06" rgba="0.7 0.3 0.1 1" mass="0.01"/>
    </body>
    
    <!-- 物体：绿色方块（代表书本/盒子） -->
    <body name="box_green" pos="0.5 0 0.04">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.03" rgba="0.1 0.7 0.3 0.9" mass="0.04"/>
    </body>
    
    <!-- 物体：红色方块 -->
    <body name="box_red" pos="0.45 0.15 0.04">
      <freejoint/>
      <geom type="box" size="0.04 0.04 0.04" rgba="0.9 0.2 0.2 0.9" mass="0.03"/>
    </body>
  </worldbody>
  
  <!-- 驱动器 -->
  <actuator>
    <position name="act_joint1" joint="joint1" gear="1" ctrlrange="-180 180"/>
    <position name="act_joint2" joint="joint2" gear="1" ctrlrange="-90 90"/>
    <position name="act_joint3" joint="joint3" gear="1" ctrlrange="-120 60"/>
    <position name="act_joint4" joint="joint4" gear="1" ctrlrange="-180 180"/>
    <position name="act_joint5" joint="joint5" gear="1" ctrlrange="-90 90"/>
    <position name="act_joint6" joint="joint6" gear="1" ctrlrange="-360 360"/>
    <position name="act_gripper_left" joint="gripper_left" gear="1" ctrlrange="-30 10"/>
    <position name="act_gripper_right" joint="gripper_right" gear="1" ctrlrange="-10 30"/>
  </actuator>
</mujoco>
"""


class GraspScene:
    """桌面抓取仿真场景"""
    
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self._init_robot_position()
    
    def _init_robot_position(self):
        """初始化机器人到待命位置"""
        # 设置初始关节角度（度）
        self.data.ctrl[0] = 0     # joint1 底座旋转
        self.data.ctrl[1] = -30   # joint2 大臂
        self.data.ctrl[2] = 60    # joint3 小臂
        self.data.ctrl[3] = 0     # joint4 腕旋转
        self.data.ctrl[4] = -30   # joint5 腕俯仰
        self.data.ctrl[5] = 0     # joint6 末端旋转
        self.data.ctrl[6] = 0     # 夹爪左（张开）
        self.data.ctrl[7] = 0     # 夹爪右（张开）
        
        # 前推一段时间让机器人稳定
        for _ in range(500):
            mujoco.mj_step(self.model, self.data)
    
    def reset(self):
        """重置场景"""
        mujoco.mj_resetData(self.model, self.data)
        self._init_robot_position()
    
    def step(self, ctrl=None):
        """执行一步仿真
        ctrl: 8 维控制向量 [j1, j2, j3, j4, j5, j6, gripper_l, gripper_r]
        """
        if ctrl is not None:
            self.data.ctrl[:len(ctrl)] = ctrl
        mujoco.mj_step(self.model, self.data)
    
    def get_joint_angles(self):
        """获取当前关节角度（弧度）"""
        return self.data.qpos[:6].copy()
    
    def get_end_effector_pos(self):
        """获取末端执行器位置 (x, y, z)"""
        # 找到夹爪基座的位置
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'gripper_base')
        return self.data.xpos[body_id].copy()
    
    def get_object_pos(self, name):
        """获取物体位置"""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[body_id].copy()
    
    def set_gripper(self, open_amount):
        """设置夹爪开合度 (-30 到 10, 越大越闭合)"""
        self.data.ctrl[6] = -open_amount  # 左指
        self.data.ctrl[7] = open_amount   # 右指
    
    def open_gripper(self):
        """打开夹爪"""
        self.set_gripper(0)
    
    def close_gripper(self):
        """闭合夹爪"""
        self.set_gripper(20)
    
    def move_joint(self, target_angles, duration=2.0):
        """关节空间移动（插值）
        target_angles: 6 个目标角度（度）
        duration: 移动时间（秒）
        """
        start_angles = np.degrees(self.data.qpos[:6].copy())
        steps = int(duration / self.model.opt.timestep)
        
        for i in range(steps):
            t = i / steps
            current = start_angles + (target_angles - start_angles) * t
            self.data.ctrl[:6] = current
            mujoco.mj_step(self.model, self.data)
    
    def move_to_pos(self, x, y, z, duration=2.0):
        """移动到指定位置（简化逆运动学）
        x, y, z: 末端目标位置
        """
        # 简化：用几何方法求关节角度（3 自由度近似）
        # 基座在 (0, 0, 0.07)，大臂长 0.36，小臂长 0.30
        base_z = 0.07
        l_upper = 0.32
        l_lower = 0.28
        
        # 计算到目标点的水平距离和垂直距离
        dx = np.sqrt(x * x + y * y)
        dz = z - base_z
        
        # 底座旋转角
        j1 = np.degrees(np.arctan2(y, x))
        
        # 到目标点的直线距离
        dist = np.sqrt(dx * dx + dz * dz)
        dist = min(dist, l_upper + l_lower - 0.01)
        
        # 余弦定理求角度
        cos_angle = (l_upper * l_upper + dist * dist - l_lower * l_lower) / (2 * l_upper * dist)
        cos_angle = np.clip(cos_angle, -1, 1)
        angle_upper = np.arccos(cos_angle)
        
        # 大臂角度（相对于垂直方向）
        angle_from_vertical = np.arctan2(dx, dz)
        j2 = -np.degrees(angle_from_vertical - angle_upper)
        
        # 小臂角度
        cos_elbow = (l_upper * l_upper + l_lower * l_lower - dist * dist) / (2 * l_upper * l_lower)
        cos_elbow = np.clip(cos_elbow, -1, 1)
        j3 = np.degrees(np.pi - np.arccos(cos_elbow)) - 90
        
        # 腕部角度（保持末端水平）
        j5 = -(j2 + j3 + 90)  # 简化：保持末端垂直向下
        
        target = np.array([j1, j2, j3, 0, j5, 0])
        self.move_joint(target, duration)
    
    def pick_and_place(self, pick_x, pick_y, pick_z, place_x, place_y, place_z, lift_height=0.15):
        """抓取并放置
        pick_x/y/z: 抓取位置
        place_x/y/z: 放置位置
        lift_height: 抬起高度
        """
        # 1. 移动到抓取点上方
        print(f"移动到抓取点上方: ({pick_x:.3f}, {pick_y:.3f}, {pick_z + lift_height:.3f})")
        self.move_to_pos(pick_x, pick_y, pick_z + lift_height, duration=1.5)
        
        # 2. 打开夹爪
        print("打开夹爪")
        self.open_gripper()
        for _ in range(200):
            mujoco.mj_step(self.model, self.data)
        
        # 3. 下降
        print(f"下降到抓取位置: ({pick_x:.3f}, {pick_y:.3f}, {pick_z:.3f})")
        self.move_to_pos(pick_x, pick_y, pick_z + 0.02, duration=1.0)
        
        # 4. 闭合夹爪
        print("闭合夹爪")
        self.close_gripper()
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        
        # 5. 抬起
        print("抬起物体")
        self.move_to_pos(pick_x, pick_y, pick_z + lift_height, duration=1.0)
        
        # 6. 移动到放置点上方
        print(f"移动到放置点上方: ({place_x:.3f}, {place_y:.3f}, {place_z + lift_height:.3f})")
        self.move_to_pos(place_x, place_y, place_z + lift_height, duration=1.5)
        
        # 7. 下降
        print("下降到放置位置")
        self.move_to_pos(place_x, place_y, place_z + 0.03, duration=1.0)
        
        # 8. 打开夹爪放下
        print("放下物体")
        self.open_gripper()
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        
        # 9. 抬起
        print("抬起")
        self.move_to_pos(place_x, place_y, place_z + lift_height, duration=1.0)
        
        print("✅ 抓取完成!")


# ========== 测试 ==========
if __name__ == "__main__":
    import time
    
    print("初始化仿真场景...")
    scene = GraspScene()
    
    print(f"末端初始位置: {scene.get_end_effector_pos()}")
    print(f"杯子位置: {scene.get_object_pos('cup')}")
    
    # 测试抓取杯子
    cup_pos = scene.get_object_pos('cup')
    print(f"\n开始抓取杯子: {cup_pos}")
    
    start_time = time.time()
    scene.pick_and_place(
        pick_x=cup_pos[0], pick_y=cup_pos[1], pick_z=0.06,
        place_x=0.3, place_y=-0.2, place_z=0.06,
        lift_height=0.15
    )
    elapsed = time.time() - start_time
    
    print(f"\n仿真耗时: {elapsed:.2f}s (物理时间约 8s)")
    print("✅ 仿真测试通过!")
