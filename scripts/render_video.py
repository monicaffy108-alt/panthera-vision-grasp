"""
渲染抓取仿真视频（无需 GUI）
输出: grasp_demo.mp4
"""
import mujoco
import numpy as np
import cv2
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# 带相机的场景（在原场景基础上加了一个固定相机）
SCENE_WITH_CAMERA = """
<mujoco model="grasp_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2"/>
    <map fogstart="0" fogend="10"/>
  </visual>
  
  <worldbody>
    <!-- 地面 -->
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.7 0.75 0.7 1"/>
    
    <!-- 桌面 -->
    <body name="table" pos="0 0 0">
      <geom type="box" size="0.5 0.5 0.03" pos="0.3 0 0.015" rgba="0.55 0.45 0.35 1"/>
    </body>
    
    <!-- 相机：斜俯视角度 -->
    <camera name="main_cam" pos="0.6 -0.7 0.6" xyaxes="0.7 0.7 0 -0.3 0.3 0.9"/>
    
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
    
    <!-- 物体：绿色方块 -->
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


def simple_ik(x, y, z):
    """简化逆运动学，返回6个关节角（度）"""
    base_z = 0.07
    l_upper = 0.32
    l_lower = 0.28
    
    dx = np.sqrt(x * x + y * y)
    dz = z - base_z
    dist = np.sqrt(dx * dx + dz * dz)
    dist = min(dist, l_upper + l_lower - 0.01)
    
    j1 = np.degrees(np.arctan2(y, x))
    
    cos_angle = (l_upper * l_upper + dist * dist - l_lower * l_lower) / (2 * l_upper * dist)
    cos_angle = np.clip(cos_angle, -1, 1)
    angle_upper = np.arccos(cos_angle)
    
    angle_from_vertical = np.arctan2(dx, dz)
    j2 = -np.degrees(angle_from_vertical - angle_upper)
    
    cos_elbow = (l_upper * l_upper + l_lower * l_lower - dist * dist) / (2 * l_upper * l_lower)
    cos_elbow = np.clip(cos_elbow, -1, 1)
    j3 = np.degrees(np.pi - np.arccos(cos_elbow)) - 90
    
    j5 = -(j2 + j3 + 90)
    
    return np.array([j1, j2, j3, 0, j5, 0])


def render_video(output_path='grasp_demo.mp4', fps=30):
    """渲染完整抓取演示视频"""
    print("🎬 渲染抓取演示视频...")
    
    model = mujoco.MjModel.from_xml_string(SCENE_WITH_CAMERA)
    data = mujoco.MjData(model)
    
    # 初始化
    data.ctrl[0] = 0
    data.ctrl[1] = -30
    data.ctrl[2] = 60
    data.ctrl[3] = 0
    data.ctrl[4] = -30
    data.ctrl[5] = 0
    data.ctrl[6] = 0
    data.ctrl[7] = 0
    
    for _ in range(500):
        mujoco.mj_step(model, data)
    
    # 渲染器
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    # 找杯子位置
    cup_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cup')
    cup_pos = data.xpos[cup_id].copy()
    print(f"杯子位置: ({cup_pos[0]:.3f}, {cup_pos[1]:.3f}, {cup_pos[2]:.3f})")
    
    # 定义关键帧动作序列: (描述, 持续时间秒, 目标关节角, 夹爪状态 'open'/'close'/'keep')
    home = simple_ik(0.2, 0, 0.3)
    above_cup = simple_ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.15)
    at_cup = simple_ik(cup_pos[0], cup_pos[1], cup_pos[2] + 0.01)
    above_place = simple_ik(0.35, -0.2, cup_pos[2] + 0.15)
    at_place = simple_ik(0.35, -0.2, cup_pos[2] + 0.01)
    
    keyframes = [
        ("待命位置", 1.0, home, 'keep'),
        ("移动到杯子上方", 1.5, above_cup, 'keep'),
        ("打开夹爪", 0.4, above_cup, 'open'),
        ("下降抓取", 1.0, at_cup, 'open'),
        ("闭合夹爪", 0.5, at_cup, 'close'),
        ("抓起杯子", 0.8, above_cup, 'close'),
        ("移动到放置位上方", 1.5, above_place, 'close'),
        ("下降放置", 0.8, at_place, 'close'),
        ("打开夹爪放下", 0.5, at_place, 'open'),
        ("抬起", 0.8, above_place, 'open'),
        ("回到待命位置", 1.3, home, 'keep'),
    ]
    
    total_duration = sum(kf[1] for kf in keyframes)
    total_frames = int(total_duration * fps)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps, (640, 480))
    
    steps_per_frame = int(1.0 / (model.opt.timestep * fps))
    
    print(f"总时长: {total_duration:.1f}s, 总帧数: {total_frames}")
    
    frame_idx = 0
    prev_joint = home.copy()
    
    for kf_idx, (name, duration, target_joint, gripper_state) in enumerate(keyframes):
        kf_frames = int(duration * fps)
        print(f"  [{kf_idx+1}/{len(keyframes)}] {name} ({kf_frames}帧)")
        
        for f in range(kf_frames):
            t = f / max(kf_frames - 1, 1)
            
            # 关节角插值
            current_joint = prev_joint + (target_joint - prev_joint) * t
            data.ctrl[:6] = current_joint
            
            # 夹爪
            if gripper_state == 'open':
                data.ctrl[6] = 0
                data.ctrl[7] = 0
            elif gripper_state == 'close':
                data.ctrl[6] = -15
                data.ctrl[7] = 15
            
            # 步进仿真
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)
            
            # 渲染
            renderer.update_scene(data, camera='main_cam')
            pixels = renderer.render()
            frame = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            
            # 添加文字说明
            cv2.putText(frame, name, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", (20, 460),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            video.write(frame)
            frame_idx += 1
        
        prev_joint = target_joint.copy()
    
    video.release()
    renderer.close()
    
    print(f"\n✅ 视频已生成: {output_path}")
    print(f"   时长: {total_duration:.1f}s")
    print(f"   帧数: {frame_idx}")


if __name__ == "__main__":
    render_video('grasp_demo.mp4', fps=30)
