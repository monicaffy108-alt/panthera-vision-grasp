"""
超简单 viewer 测试 - 只看能不能打开窗口
"""
import mujoco
import mujoco.viewer
import sys

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 0.1" rgba="0.7 0.7 0.7 1"/>
    <body pos="0 0 0.2">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

print("Step 1: 创建 model...")
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
print("  ✅ 成功")

print("Step 2: 打开 viewer...")
try:
    mujoco.viewer.launch(model, data)
    print("  ✅ viewer 打开并正常关闭了")
except Exception as e:
    print(f"  ❌ 错误: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n完成！")
