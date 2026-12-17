import mujoco
print('MuJoCo version:', mujoco.__version__)

xml = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 0.1" rgba="0.8 0.9 0.8 1"/>
    <body name="box" pos="0 0 0.5">
      <geom type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
print('✅ MuJoCo works! Bodies:', model.nbody)
