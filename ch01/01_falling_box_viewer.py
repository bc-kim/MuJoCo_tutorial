"""Lecture 1, slide 34: first simulation, a falling box (launch_passive: slide 33).

The model is written as an MJCF string, compiled into an mjModel (constant),
and stepped with mj_step while a passive viewer watches.

Run:   python 01_falling_box_viewer.py
macOS: mjpython 01_falling_box_viewer.py   (launch_passive needs mjpython)

In the viewer: double-click a body to select it, Ctrl + drag to push it,
Space to pause.
"""

import time

import mujoco
import mujoco.viewer

import viz  # noqa: F401  (closing the viewer window waits until it is gone)

xml = """<mujoco><worldbody>
  <light pos="0 0 3"/>
  <geom type="plane" size="1 1 .1"/>
  <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
</worldbody></mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)  # constant model
d = mujoco.MjData(m)                     # changing state

with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        step_start = time.perf_counter()

        mujoco.mj_step(m, d)  # advance the state by one time step h
        v.sync()              # copy the new state to the viewer

        # The slide version runs as fast as the CPU allows. Sleeping for the
        # rest of the time step keeps the motion at real-time speed instead.
        remaining = m.opt.timestep - (time.perf_counter() - step_start)
        if remaining > 0:
            time.sleep(remaining)
