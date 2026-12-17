"""
MuJoCo viewer 测试 - 确认机械臂能动
运行后应该看到一个三连杆机械臂在动
"""
import mujoco
import mujoco.viewer
import time
import numpy as np
import sys


XML = """
<mujoco model="test_arm">
  <compiler angle="degree"/>
  <option timestep="0.01"/>
  
  <worldbody>
    <light pos="0.5 -0.5 1" dir="-0.5 0.5 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.7 0.75 0.7 1"/>
    
    <!-- 基座 -->
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.08 0.05" rgba="0.3 0.3 0.35 1"/>
      
      <!-- 关节1：垂直旋转 -->
      <body name="link1" pos="0 0 0.05">
        <joint name="j1" type="hinge" axis="0 0 1" range="-180 180"/>
        <geom type="cylinder" size="0.06 0.04" rgba="0.5 0.5 0.6 1"/>
        
        <!-- 关节2：前后摆动 -->
        <body name="link2" pos="0 0 0.04">
          <joint name="j2" type="hinge" axis="0 1 0" range="-120 30"/>
          <geom type="box" size="0.04 0.04 0.2" pos="0 0 0.2" rgba="0.7 0.4 0.9 1"/>
          
          <!-- 关节3：小臂 -->
          <body name="link3" pos="0 0 0.4">
            <joint name="j3" type="hinge" axis="0 1 0" range="-60 120"/>
            <geom type="box" size="0.03 0.03 0.18" pos="0 0 0.18" rgba="0.4 0.6 1 1"/>
            
            <!-- 末端小球 -->
            <body name="ee" pos="0 0 0.36">
              <geom type="sphere" size="0.02" rgba="1 0.3 0.3 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    
    <!-- 目标物体 -->
    <body name="target" pos="0.4 0.2 0.05">
      <geom type="box" size="0.05 0.05 0.05" rgba="0.2 0.8 0.4 1"/>
    </body>
  </worldbody>
  
  <!-- 用 motor actuator（最基础的类型，不会出错） -->
  <actuator>
    <motor name="m1" joint="j1" gear="1" ctrllimited="true" ctrlrange="-50 50"/>
    <motor name="m2" joint="j2" gear="1" ctrllimited="true" ctrlrange="-30 30"/>
    <motor name="m3" joint="j3" gear="1" ctrllimited="true" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    print("=" * 60)
    print("MuJoCo Viewer Test")
    print("=" * 60)
    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Number of joints: {model.njnt}")
    print(f"Number of actuators: {model.nu}")
    print()
    print("Controls:")
    print("  Left drag   -> rotate view")
    print("  Right drag  -> pan")
    print("  Scroll      -> zoom")
    print("  Space       -> pause/play")
    print("  ESC         -> quit")
    print()
    print("The arm SHOULD be moving. If not, there is a bug.")
    print("=" * 60)
    print()
    
    # 用 launch（非 passive）模式，这是 MuJoCo 最基础的 viewer 模式
    # 在这种模式下，viewer 自己控制仿真循环
    # 我们用 mjcb_control 回调来注入控制信号
    
    t_global = [0.0]
    
    def my_control(model, data):
        """控制回调函数，每一步仿真都会调用"""
        t = t_global[0]
        # 三个关节用不同频率的正弦波，让动作看起来自然
        data.ctrl[0] = 30 * np.sin(t * 0.8)   # 底座左右
        data.ctrl[1] = 10 * np.sin(t * 0.5)   # 大臂
        data.ctrl[2] = 10 * np.sin(t * 0.7)   # 小臂
        t_global[0] += model.opt.timestep
    
    # 注册控制回调
    mujoco.set_mjcb_control(my_control)
    
    try:
        print("Opening viewer...")
        mujoco.viewer.launch(model, data)
        print("\nViewer closed.")
    
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        mujoco.set_mjcb_control(None)
        sys.exit(1)
    
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
