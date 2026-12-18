"""Lecture 4, slide 21: from a depth image to 3D points.

Slide 20 rendered depth in metres. With the camera's field of view and pose
every pixel becomes a 3D point (the pinhole model, Calibration 2-1, 2-2):

    f = (H / 2) / tan(fovy / 2)                       focal length in pixels
    p_cam = depth * ((u - cx) / f, -(v - cy) / f, -1)  MuJoCo cameras look along -z
    p_world = cam_xpos + cam_xmat @ p_cam

One detail decides whether the result is right: MuJoCo's depth is the
distance along the camera's viewing axis (z-depth), not along the ray. Read
it as a ray length and a flat floor comes out curved.

Test: a 1.2 m floor and two boxes (tops at 0.10 and 0.20 m), a 640 x 480
camera 1.0 m from the origin looking down at 60 degrees, fovy 60 degrees.
Pixels that see nothing (background) are left out using a segmentation render. The points are checked
against the known geometry: floor at z = 0, box tops at their heights.

Printed: errors for both readings and the render time. Saved:
outputs/17_depth_points.png. Then the plot window.

Run:   python 17_depth_points.py
       python 17_depth_points.py --no-window   (terminal + PNG only)
On a server without a display: MUJOCO_GL=egl python 17_depth_points.py --no-window
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

W, H = 640, 480
XML = """
<mujoco>
  <visual><global offwidth="640" offheight="480"/><map znear="0.05" zfar="10"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0.6 0.6 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="low" type="box" pos="-0.12 0.05 0.05" size="0.08 0.08 0.05" rgba="0.85 0.45 0.1 1"/>
    <geom name="high" type="box" pos="0.14 -0.06 0.10" size="0.06 0.06 0.10" rgba="0.18 0.31 0.25 1"/>
    <camera name="cam" pos="0 -0.5 0.866" xyaxes="1 0 0 0 0.866 0.5" fovy="60"/>
  </worldbody>
</mujoco>"""


def back_project(m, d, depth, as_ray=False):
    cam = m.camera("cam").id
    f = (H / 2) / np.tan(np.radians(m.cam_fovy[cam]) / 2)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x, y = (u - W / 2) / f, -(v - H / 2) / f
    if as_ray:                     # wrong: treat depth as the length of the ray
        z = depth / np.sqrt(1 + x * x + y * y)
    else:                          # right: depth is the distance along the axis
        z = depth
    p_cam = np.stack([x * z, y * z, -z], -1).reshape(-1, 3)
    R = d.cam_xmat[cam].reshape(3, 3)
    return p_cam @ R.T + d.cam_xpos[cam]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera="cam")
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(d, camera="cam")
        start = time.perf_counter()
        depth = r.render()
        t_render = time.perf_counter() - start
        # segmentation tells which geom each pixel sees
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="cam")
        seg = r.render()[..., 0].reshape(-1)

    ids = {n: m.geom(n).id for n in ("floor", "low", "high")}
    truth = {"floor": 0.0, "low": 0.10, "high": 0.20}
    f = (H / 2) / np.tan(np.radians(60) / 2)
    seen = seg >= 0
    dflat = depth.reshape(-1)[seen]
    print(f"{W} x {H} camera, fovy 60 deg: f = (H/2) / tan(fovy/2) = {f:.1f} px; "
          f"depth {dflat.min():.3f} ... {dflat.max():.3f} m on the scene; one depth render {t_render * 1e3:.0f} ms")
    print("\n  surface      truth     depth along the axis (right)      depth as ray length (wrong)")
    pts = {k: back_project(m, d, depth, k) for k in (False, True)}
    res = {}
    foot = {"low": ((-0.12, 0.05), 0.08), "high": ((0.14, -0.06), 0.06)}
    for name, gid in ids.items():
        sel = seg == gid
        if name != "floor":   # top face: pixels of this box inside its footprint
            (cx, cy), half = foot[name]
            xy = pts[False][:, :2]
            sel = sel & (np.abs(xy[:, 0] - cx) < half - 0.003) & (np.abs(xy[:, 1] - cy) < half - 0.003) \
                & (pts[False][:, 2] > truth[name] - 0.02)
        row = []
        for k in (False, True):
            z = pts[k][sel, 2]
            row.append((z.mean(), np.abs(z - truth[name]).max()))
        res[name] = row
        label = "floor" if name == "floor" else name + " top"
        print(f"  {label:10s} {truth[name]:5.3f} m   mean {row[0][0]:.4f} m, max error {row[0][1] * 1e3:6.2f} mm"
              f"    mean {row[1][0]:.4f} m, max error {row[1][1] * 1e3:6.1f} mm")
    c = pts[False][ids["floor"] == seg]
    print(f"\n  floor points: {len(c)}, flat to {np.abs(c[:, 2]).max() * 1e3:.2f} mm when depth is read as z-depth;"
          f" read as a ray length the floor bends by up to {res['floor'][1][1] * 1e3:.0f} mm at the corners")

    fig = plt.figure(figsize=(10.5, 3.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(rgb)
    ax1.set(title="RGB", xticks=[], yticks=[])
    ax2 = fig.add_subplot(1, 3, 2)
    im = ax2.imshow(depth, cmap="viridis")
    ax2.set(title="depth [m] (z along the axis)", xticks=[], yticks=[])
    fig.colorbar(im, ax=ax2, fraction=0.035)
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    p = pts[False][seg >= 0][::17]
    ax3.scatter(p[:, 0], p[:, 1], p[:, 2], c=p[:, 2], s=1, cmap="viridis")
    ax3.set(title="back-projected points", xlabel="x", ylabel="y", zlabel="z")
    ax3.view_init(25, -60)
    fig.tight_layout()
    fig.savefig(OUT / "17_depth_points.png", dpi=150)
    print(f"\nSaved {OUT / '17_depth_points.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
