"""Lecture 2, slide 26: collision geoms, visual geoms and the bit-mask rule.

    A and B collide  <=>  (contype_A & conaffinity_B) != 0
                       or (contype_B & conaffinity_A) != 0

contype and conaffinity are 32-bit masks. A visual geom has both set to 0,
so it never collides. With different bits you can, for example, let the
robot touch objects and the floor but not itself.

The script predicts every pair with the rule, then checks the prediction
against the contacts MuJoCo actually finds (mj_forward on overlapping geoms).

Then a MuJoCo viewer drops the same spheres on each other:
    robot_a, robot_b (blue)  overlap on the floor and stay so (2 & 1 = 0)
    object (green)           falls on the robots and rests on them
    visual (grey)            falls through everything, floor included
Contact points are drawn; panels show the rule for every pair and the
pairs MuJoCo finds right now; a plot shows the height of each sphere.
Space pauses, Right arrow steps once while paused, Backspace restarts.

Run:   python 09_collision_filtering.py
       python 09_collision_filtering.py --speed 1     (real time; default 0.5x)
       python 09_collision_filtering.py --no-window   (terminal output only)
macOS: mjpython 09_collision_filtering.py
"""

import argparse
import itertools
import time

import mujoco

import viz

# Bits: 1 = "world" (floor, objects), 2 = "robot"
#   robot links : contype 2, conaffinity 1  -> touch the world, not each other
#   objects     : contype 1, conaffinity 3  -> touch the world and the robot
#   visual mesh : contype 0, conaffinity 0  -> never
GEOMS = {
    #  name        contype conaffinity  position
    "floor":     (1, 1, None),
    "robot_a":   (2, 1, (0.00, 0, 0.05)),
    "robot_b":   (2, 1, (0.06, 0, 0.05)),
    "object":    (1, 3, (0.03, 0.05, 0.05)),
    "visual":    (0, 0, (0.03, -0.05, 0.05)),
}

COLORS = {"robot_a": ".2 .45 .9 .8", "robot_b": ".3 .6 1 .8",
          "object": ".25 .75 .3 .8", "visual": ".6 .6 .6 .5"}
geoms_xml = []
for name, (ct, ca, pos) in GEOMS.items():
    if pos is None:
        geoms_xml.append(f'<geom name="{name}" type="plane" size="1 1 .1" '
                         f'contype="{ct}" conaffinity="{ca}" rgba=".9 .9 .9 1"/>'
                         '<light pos="0 0 2"/>')
    else:
        # All spheres overlap their neighbours and sink 1 cm into the floor
        geoms_xml.append(
            f'<body pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint/>'
            f'<geom name="{name}" type="sphere" size="0.06" '
            f'contype="{ct}" conaffinity="{ca}" rgba="{COLORS[name]}"/></body>')
m = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody>" + "".join(geoms_xml) + "</worldbody></mujoco>")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

found = {tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name)))
         for c in d.contact[:d.ncon]}

print(f"{'pair':22s} {'rule':>8s} {'MuJoCo':>8s}")
for a, b in itertools.combinations(GEOMS, 2):
    ct_a, ca_a, _ = GEOMS[a]
    ct_b, ca_b, _ = GEOMS[b]
    rule = bool((ct_a & ca_b) or (ct_b & ca_a))
    seen = tuple(sorted((a, b))) in found
    flag = "" if rule == seen else "   <- differs"
    print(f"{a + ' - ' + b:22s} {str(rule):>8s} {str(seen):>8s}{flag}")

print("\nrobot_a - robot_b: 2 & 1 = 0 both ways, so the links do not collide")
print("robot - object:   2 & 3 = 2, so they do")
print("Other filters: a body never collides with its parent (unless "
      "<flag filterparent>\nis disabled), <exclude> removes a body pair, "
      "and <pair> adds one explicitly.")


# ==========================================================================
# Window: let the spheres fall and push each other
# ==========================================================================
T_END = 3.0
# Start positions in the viewer: the robots overlap on the floor; the
# object and the visual sphere drop on them from above.
START = {"robot_a": (0.0, 0, 0.06), "robot_b": (0.06, 0, 0.06),
         "object": (0.03, 0, 0.3), "visual": (0.03, 0, 0.55)}
SPHERES = ["robot_a", "robot_b", "object", "visual"]
RGB = [(0.2, 0.45, 0.9), (0.45, 0.7, 1.0), (0.25, 0.75, 0.3), (0.7, 0.7, 0.7)]


def pair_name(c):
    return " - ".join(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name)))


def show_viewer(speed):
    import mujoco.viewer

    dv = mujoco.MjData(m)
    keys = viz.Keys()
    fig = viz.make_figure("sphere height z [m]", [0, T_END], [-0.3, 0.6],
                          [(n, c) for n, c in zip(SPHERES, RGB)], grid=(4, 4))
    rule_rows = []
    for a, b in itertools.combinations(GEOMS, 2):
        ct_a, ca_a, _ = GEOMS[a]
        ct_b, ca_b, _ = GEOMS[b]
        rule = bool((ct_a & ca_b) or (ct_b & ca_a))
        rule_rows.append((a, b, ct_a, ca_a, ct_b, ca_b, rule))
    seen = set()

    def reset():
        mujoco.mj_resetData(m, dv)
        for i, n in enumerate(SPHERES):
            dv.qpos[7 * i:7 * i + 3] = START[n]
        mujoco.mj_forward(m, dv)
        viz.clear(fig)
        seen.clear()

    def tick():
        if dv.time >= T_END:
            return
        mujoco.mj_step(m, dv)
        seen.update(pair_name(c) for c in dv.contact[:dv.ncon])
        if round(dv.time / m.opt.timestep) % 5 == 0:
            for i, n in enumerate(SPHERES):
                viz.add_point(fig, i, dv.time, dv.body(i + 1).xpos[2])

    def rule_panel():
        labels = ["pair", ""]
        values = ["(ct_A & ca_B) or (ct_B & ca_A)      collides?   seen", ""]
        for a, b, ct_a, ca_a, ct_b, ca_b, rule in rule_rows:
            labels.append(f"{a} - {b}")
            seen_now = " - ".join(sorted((a, b))) in seen
            values.append(f"({ct_a} & {ca_b}) or ({ct_b} & {ca_a}) = "
                          f"{(ct_a & ca_b) | (ct_b & ca_a)}      "
                          f"{'yes' if rule else 'no '}          "
                          f"{'yes' if seen_now else '-'}")
        return "\n".join(labels), "\n".join(values)

    def contact_panel():
        now = sorted({pair_name(c) for c in dv.contact[:dv.ncon]})
        return ("\n".join(["contacts now (" + str(dv.ncon) + ")"] + now), "")

    def decorate(scn):
        for i, n in enumerate(SPHERES):
            p = dv.body(i + 1).xpos
            ct, ca, _ = GEOMS[n]
            if p[2] > -0.3:
                viz.add_label(scn, p + [0, 0, 0.08 + 0.03 * (i % 2)],
                              f"{n} ({ct},{ca})")

    per_frame = 4
    frame_dt = per_frame * m.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m, dv, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.2, -10, 90
        v.cam.lookat[:] = [-0.12, 0, 0.18]
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *rule_panel()),
                (viz.FONT, viz.GRID.mjGRID_TOPRIGHT, *contact_panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="start again",
                                 extra=[("time", f"{dv.time:.3f} s"),
                                        ("labels", "name (contype, "
                                         "conaffinity)")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no window")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    if not args.no_window:
        print("\nOpening the viewer: the same spheres, falling.")
        show_viewer(args.speed)
