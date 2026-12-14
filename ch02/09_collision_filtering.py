"""Lecture 2, slide 15: collision geoms, visual geoms and the bit-mask rule.

    A and B collide  <=>  (contype_A & conaffinity_B) != 0
                       or (contype_B & conaffinity_A) != 0

contype and conaffinity are 32-bit masks. A visual geom has both set to 0,
so it never collides. With different bits you can, for example, let the
robot touch objects and the floor but not itself.

The script predicts every pair with the rule, then checks the prediction
against the contacts MuJoCo actually finds (mj_forward on overlapping geoms).

Run:   python 09_collision_filtering.py
"""

import itertools

import mujoco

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

geoms_xml = []
for name, (ct, ca, pos) in GEOMS.items():
    if pos is None:
        geoms_xml.append(f'<geom name="{name}" type="plane" size="1 1 .1" '
                         f'contype="{ct}" conaffinity="{ca}"/>')
    else:
        # All spheres overlap their neighbours and sink 1 cm into the floor
        geoms_xml.append(
            f'<body pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint/>'
            f'<geom name="{name}" type="sphere" size="0.06" '
            f'contype="{ct}" conaffinity="{ca}"/></body>')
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
