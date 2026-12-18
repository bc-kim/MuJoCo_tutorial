"""Window helpers shared by the Lecture 6 scripts (not a lecture topic).

Every numbered script prints its results to the terminal first. Unless it is
started with --no-window, it then opens windows that show the same ideas:
the MuJoCo viewer with text panels and live plots, and/or matplotlib figures.

This module holds the parts that are the same in every script:
  Keys              key_callback for the viewer: Space pauses / resumes,
                    Right arrow advances one step while paused, Backspace
                    resets the episode, plus script-specific keys
  make_figure ...   MjvFigure plots drawn inside the viewer
  show_overlays     text panels + figures (called OUTSIDE v.lock())
  add_world, ...    extra worlds and marker geoms drawn into v.user_scn
  run_gym_viewer    play one Gymnasium env, one env.step per frame
  play_reach        trained ReachEnv policies, side by side, same goals
  font, text        labels drawn on rendered frames for the saved videos

Two rules learned the hard way (see ch01):
  * v.set_texts and v.set_figures wait for the render thread, which needs
    the viewer lock: calling them inside `with v.lock():` freezes the window.
  * Figure rectangles are in window pixels: add the viewport origin
    (v.viewport.left/bottom), which moves when a side panel is shown.
"""

import threading
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos
COLORS = [(0.25, 0.55, 0.95), (0.95, 0.55, 0.15), (0.3, 0.8, 0.35),
          (0.9, 0.3, 0.35), (0.7, 0.45, 0.9), (0.95, 0.85, 0.2)]


# --------------------------------------------------------------------------
# The viewer's own one-key shortcuts
# --------------------------------------------------------------------------
# Even with the side UI hidden, the viewer reacts to many keys itself: most
# letters toggle a visualisation flag (C contacts, T transparent, ...;
# mujoco.mjVISSTRING), the digits 0-5 toggle geom groups (Shift: site groups)
# and S W R L K G / , toggle rendering flags (mjRNDSTRING); Tab [ ] - = Esc
# PageUp F6 F7 also do something. Our key_callback still receives these keys.
# Scripts therefore never bind a rendering-flag key or one of the viewer's
# own keys (they cannot be undone through the passive handle), and KeyGuard
# undoes the viewer's toggle for the letters and digits a script does bind.
# Safe extra keys: Enter, arrows, digits 6-9, Insert / Delete / Home / End,
# F8-F12.
KEY_ENTER = 257
_VIS_FLAG = {ord(s[2].upper()): i for i, s in enumerate(mujoco.mjVISSTRING)
             if len(s[2]) == 1}
_NO_BIND = ({ord(s[2].upper()) for s in mujoco.mjRNDSTRING if len(s[2]) == 1}
            | {9, 91, 93, 45, 61, 256, 266, 295, 296})  # Tab [ ] - = Esc PgUp F6 F7


class KeyGuard:
    """Undo the viewer's own flag / group toggle for a script's extra keys.

    note(code) is called from the key callback (viewer thread), apply(v)
    once per frame inside v.lock(). While no guarded key is pending, apply()
    remembers v.opt.flags / geomgroup / sitegroup; after a guarded key it
    puts back that key's entries for a few frames (the viewer may toggle
    just before or just after our callback). Viewer keys the script does
    not bind keep working normally.
    """
    HOLD_FRAMES, HOLD_SECONDS = 3, 0.25

    def __init__(self, codes=()):
        for c in codes:
            assert c not in _NO_BIND, \
                f"key {c} ({chr(c) if c < 128 else c!r}) is a viewer shortcut"
        self.codes = {c for c in codes if c in _VIS_FLAG or 48 <= c <= 53}
        self.pending = set()
        self.saved = None
        self.frames, self.until = 0, 0.0

    def note(self, code):
        if code in self.codes:
            self.pending.add(code)
            self.frames = self.HOLD_FRAMES
            self.until = time.perf_counter() + self.HOLD_SECONDS

    def apply(self, v):
        opt = v.opt
        if not self.pending or self.saved is None:
            self.saved = (opt.flags.copy(), opt.geomgroup.copy(),
                          opt.sitegroup.copy())
            return
        flags, geomgroup, sitegroup = self.saved
        for c in list(self.pending):
            if c in _VIS_FLAG:
                opt.flags[_VIS_FLAG[c]] = flags[_VIS_FLAG[c]]
            else:                                   # digits 0-5
                opt.geomgroup[c - 48] = geomgroup[c - 48]
                opt.sitegroup[c - 48] = sitegroup[c - 48]
        self.frames -= 1
        if self.frames <= 0 and time.perf_counter() >= self.until:
            self.pending.clear()


# ==========================================================================
# Keys
# ==========================================================================
class Keys:
    """key_callback for launch_passive.

    Space pauses / resumes, Right arrow queues one step while paused,
    Backspace requests a reset. Other key codes listed in `extra` (GLFW codes:
    letters are their upper-case ASCII code, e.g. ord("D"); digits ord("1"))
    are queued for the script. The callback runs on the viewer's thread, so
    it only sets flags; the main loop acts on them. Call guard(v) once per
    frame inside v.lock() to undo the viewer's own toggles (see KeyGuard).
    """

    def __init__(self, extra=()):
        self.paused = False
        self.single = 0
        self.reset = False
        self.extra = set(extra)
        self.pressed = []
        self._guard = KeyGuard(self.extra)

    def guard(self, v):
        self._guard.apply(v)

    def __call__(self, keycode):
        self._guard.note(keycode)
        if keycode == KEY_SPACE:
            self.paused = not self.paused
        elif keycode == KEY_RIGHT and self.paused:
            self.single += 1
        elif keycode == KEY_BACKSPACE:
            self.reset = True
        elif keycode in self.extra:
            self.pressed.append(keycode)

    def take_reset(self):
        r, self.reset = self.reset, False
        if r:
            self.single = 0
        return r

    def take_keys(self):
        k, self.pressed = self.pressed, []
        return k

    def steps(self, n=1):
        """How many steps to run this frame: n while running, else the
        number of Right-arrow presses since the last frame."""
        if not self.paused:
            return n
        k, self.single = self.single, 0
        return k

    def status(self, running="running"):
        return "PAUSED" if self.paused else running


def key_help(keys, extra=(), step="one step (when paused)",
             reset="reset the episode", close="close the window"):
    """(labels, values) for the key-help panel. extra: [(key, meaning)]."""
    rows = [("Space", keys.status()), ("Right arrow", step), ("Backspace", reset)]
    rows += list(extra) + [("Close window", close)]
    return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


# ==========================================================================
# Viewer, overlays and pacing
# ==========================================================================
def launch(m, d, keys, distance=None, elevation=None, azimuth=None, lookat=None):
    """launch_passive with our key callback and the side UI hidden
    (Tab / Shift+Tab show the side panels again)."""
    import mujoco.viewer

    v = mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                     show_left_ui=False, show_right_ui=False)
    if distance is not None:
        v.cam.distance = distance
    if elevation is not None:
        v.cam.elevation = elevation
    if azimuth is not None:
        v.cam.azimuth = azimuth
    if lookat is not None:
        v.cam.lookat[:] = lookat
    return v


def show_overlays(v, texts, figures=()):
    """Text panels and figures. Call AFTER v.sync() and OUTSIDE v.lock().

    texts:   [(mjGRID_..., left column, right column)]
    figures: MjvFigures stacked from the bottom-right corner upwards, each a
             quarter of the window wide and high.
    """
    if not v.is_running():   # window closed: the call would wait forever
        return
    v.set_texts([(FONT, g, a, b) for g, a, b in texts])
    vp = v.viewport
    if figures and vp is not None and vp.width > 0:
        w, h = vp.width // 4, vp.height // 4
        x = vp.left + vp.width - w
        if not v.is_running():   # window closed: the call would wait forever
            return
        v.set_figures([(mujoco.MjrRect(x, vp.bottom + i * h, w, h), f)
                       for i, f in enumerate(figures)])


def pace(frame_start, dt):
    """Sleep so that one frame takes dt seconds of wall-clock time."""
    remaining = dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


# ==========================================================================
# Figures drawn inside the viewer
# ==========================================================================
def make_figure(title, xlabel="", names=(), colors=None, xrange=(0, 1),
                yrange=(0, 1), xformat="%.1f", yformat="%.1f", legend=True,
                grid=(4, 4)):
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.gridsize[:] = grid
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = 1                 # grow the range if a value leaves it
    fig.flg_legend = int(legend and len(names) > 0)
    fig.figurergba[3] = 0.6            # semi-transparent background
    fig.xformat = xformat              # default "%.0f" rounds the ticks
    fig.yformat = yformat
    colors = colors or COLORS
    for i, name in enumerate(names):
        fig.linename[i] = name
        fig.linergb[i] = colors[i % len(colors)]
    return fig


def clear_figure(fig, xrange=None, yrange=None):
    fig.linepnt[:] = 0
    if xrange is not None:
        fig.range[0] = xrange
    if yrange is not None:
        fig.range[1] = yrange


def add_point(fig, line, x, y):
    """Append one point; when the line is full, drop the oldest point."""
    cap = fig.linedata.shape[1] // 2
    n = fig.linepnt[line]
    if n >= cap:
        fig.linedata[line, :-2] = fig.linedata[line, 2:]
        n = cap - 1
    fig.linedata[line, 2 * n] = x
    fig.linedata[line, 2 * n + 1] = y
    fig.linepnt[line] = n + 1


def set_hline(fig, line, x0, x1, y, name=None, rgb=(0.7, 0.7, 0.7)):
    """A horizontal reference line (e.g. a threshold) as a 2-point line."""
    fig.linedata[line, :4] = [x0, y, x1, y]
    fig.linepnt[line] = 2
    fig.linergb[line] = rgb
    if name is not None:
        fig.linename[line] = name


def scroll_x(fig, x, width):
    """Keep the x axis showing the last `width` units up to x."""
    fig.range[0] = [max(0.0, x - width), max(width, x)]


# ==========================================================================
# Extra geoms in the scene
# ==========================================================================
def add_world(scn, opt, pert, m, d, offset=None, rgb=None,
              cat=mujoco.mjtCatBit.mjCAT_DYNAMIC):
    """Draw another world's bodies (its own mjModel/mjData) into user_scn,
    optionally shifted by `offset` and recoloured."""
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, cat, scn)
    for g in range(start, scn.ngeom):
        geom = scn.geoms[g]
        if offset is not None:
            geom.pos[:] = geom.pos + offset
        if rgb is not None:
            geom.rgba[:3] = rgb


def add_geom(scn, gtype, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype,
                        np.asarray(size, dtype=float), np.asarray(pos, dtype=float),
                        np.eye(3).flatten() if mat is None else np.asarray(mat).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1


def add_line(scn, p0, p1, rgba, width=0.004):
    """A thin capsule from p0 to p1 (e.g. hand -> goal)."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                         np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))
    scn.ngeom += 1


def add_arrow(scn, p0, p1, rgba, width=0.02):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width,
                         np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))
    scn.ngeom += 1


def fmt(x, precision=2, width=6):
    """Compact array formatting for panels: '[ 0.12 -1.30 ...]'."""
    return " ".join(f"{v:+{width}.{precision}f}" for v in np.ravel(x))


# ==========================================================================
# One Gymnasium environment in the viewer
# ==========================================================================
@dataclass
class Episode:
    """What run_gym_viewer knows about the running episode."""
    obs: np.ndarray = None
    action: np.ndarray = None
    reward: float = 0.0
    ret: float = 0.0
    step: int = 0
    terminated: bool = False
    truncated: bool = False
    info: dict = field(default_factory=dict)
    count: int = 0              # episodes started
    ended: list = field(default_factory=list)   # ("terminated"/"truncated", return)
    end_time: float = None      # wall-clock time the episode ended (hold)
    mode: dict = field(default_factory=dict)    # script-specific state


def run_gym_viewer(env, policy, *, dt, seed=0, panel=None, on_step=None,
                   on_reset=None, on_key=None, extra_keys=(), help_extra=(),
                   figures=(), draw=None, camera=None, track_body=None, speed=1.0,
                   hold=1.0, title_text=""):
    """Play a Gymnasium MuJoCo env in the passive viewer, one env.step per frame.

    policy(obs, ep) -> action          on_step(ep), on_reset(ep)  update plots
    panel(ep) -> (labels, values)       top-left text panel
    on_key(keycode, ep) -> True to reset (for keys listed in extra_keys)
    draw(scn, ep) adds marker geoms     figures: MjvFigures (bottom right)
    track_body: the camera follows this body (e.g. Ant's torso)
    When an episode ends the last frame is held for `hold` seconds, then the
    env resets (as SB3's VecEnv does).
    """
    u = env.unwrapped
    m = getattr(u, "model", None) or u.m
    d = getattr(u, "data", None) or u.d
    keys = Keys(extra_keys)
    ep = Episode()

    def reset(new_seed=None):
        ep.obs, ep.info = env.reset(seed=new_seed)
        ep.action = None
        ep.reward = ep.ret = 0.0
        ep.step = 0
        ep.terminated = ep.truncated = False
        ep.end_time = None
        ep.count += 1
        if on_reset is not None:
            on_reset(ep)

    with launch(m, d, keys, **(camera or {})) as v:
        if track_body is not None:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = m.body(track_body).id
        with v.lock():
            reset(seed)
        while v.is_running():
            frame_start = time.perf_counter()
            for code in keys.take_keys():
                if on_key is not None and on_key(code, ep):
                    keys.reset = True
            if keys.take_reset() or (ep.end_time is not None and not keys.paused
                                     and time.perf_counter() - ep.end_time > hold):
                with v.lock():
                    reset()
            if ep.end_time is None:
                for _ in range(keys.steps(1)):
                    with v.lock():
                        ep.action = policy(ep.obs, ep)
                        ep.obs, ep.reward, ep.terminated, ep.truncated, ep.info = \
                            env.step(ep.action)
                    ep.ret += ep.reward
                    ep.step += 1
                    if on_step is not None:
                        on_step(ep)
                    if ep.terminated or ep.truncated:
                        ep.ended.append(("terminated" if ep.terminated else "truncated",
                                         ep.ret))
                        ep.end_time = time.perf_counter()
                        break
            with v.lock():
                keys.guard(v)
                v.user_scn.ngeom = 0
                if draw is not None:
                    draw(v.user_scn, ep)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside, they freeze the viewer).
            texts = []
            if panel is not None:
                texts.append((GRID.mjGRID_TOPLEFT, *panel(ep)))
            reset_text = "reset the episode"
            labels, values = key_help(keys, help_extra, reset=reset_text)
            if title_text:
                labels, values = title_text + "\n" + labels, "\n" + values
            texts.append((GRID.mjGRID_BOTTOMLEFT, labels, values))
            show_overlays(v, texts, figures)
            pace(frame_start, dt / speed)
    return ep


# ==========================================================================
# Trained ReachEnv policies side by side (06, 08, 09)
# ==========================================================================


def tint_arm(m, rgb):
    """Colour the links of an arm model (not the pedestal, floor or goal)."""
    for g in range(m.ngeom):
        body = m.geom_bodyid[g]
        if 1 <= body <= m.body("link7").id:
            m.geom_rgba[g, :3] = 0.35 * m.geom_rgba[g, :3] + 0.65 * np.asarray(rgb)


def play_reach(arms, conditions=None, seed0=30_000, speed=1.0, spacing=1.2,
               deterministic=True, title=""):
    """Play ReachEnv policies side by side in one viewer, the same goal for all.

    arms:        [(label, policy)]; policy(obs, deterministic) -> action
                 (as returned by reach_env.load_policy)
    conditions:  {name: ReachEnv test-condition kwargs}; keys 1, 2, ... switch
                 between them (09_compare_dr.py). Default: nominal arm only.
    Each arm has its own ReachEnv (own mjModel and mjData). Arm 0 is the
    viewer's model; the others are drawn into user_scn, shifted sideways.
    """
    from reach_env import make_reach_env

    conditions = conditions or {"Nominal model": {}}
    cond_names = list(conditions)
    envs = [make_reach_env() for _ in arms]
    us = [e.unwrapped for e in envs]
    offsets = [np.array([0.0, -spacing * i, 0.0]) for i in range(len(arms))]
    colors = COLORS[:len(arms)]
    for u, rgb in zip(us, colors):
        tint_arm(u.m, rgb)
    for u in us[1:]:                       # only world 0 draws floor + pedestal
        u.m.geom_group[u.m.geom("floor").id] = 5
        u.m.geom_group[u.m.geom("pedestal").id] = 5
    m0 = us[0].m
    m0.geom_size[m0.geom("floor").id, :2] = [2.0, 1.0 + spacing * len(arms)]
    goal_geom = [u.m.body_geomadr[u.m.body("goal").id] for u in us]

    st = dict(cond=0, seed=seed0, det=deterministic, done=[False] * len(arms),
              succ=[0] * len(arms), n=0, end_time=None, obs=[None] * len(arms),
              dist=[0.0] * len(arms), result=[""] * len(arms), steps=0)
    stats = {}   # (condition, arm) -> [successes, episodes]

    keys = Keys([ord(str(i + 1)) for i in range(min(len(cond_names), 9))] + [ord("D")])
    # Distances are clipped at 20 cm so that the 1 cm success line stays visible.
    fig = make_figure("distance hand - goal [cm], clipped at 20", "time in episode [s]",
                      names=[a[0] for a in arms], colors=colors,
                      xrange=(0, 5), yrange=(0, 20), yformat="%.0f", grid=(6, 5))
    fig.flg_extend = 0
    nline = len(arms)

    def set_condition(i):
        st["cond"] = i
        kw = conditions[cond_names[i]]
        for u in us:
            u.mass_scale = kw.get("mass_scale", 1.0)
            u.strength_scale = kw.get("strength_scale", 1.0)
            u.push_force = kw.get("push_force", 0.0)
            u.fixed_delay = kw.get("delay_steps", 0)

    def reset():
        for i, e in enumerate(envs):
            st["obs"][i], _ = e.reset(seed=st["seed"])      # same goal for all
            st["done"][i] = False
            st["result"][i] = ""
            st["dist"][i] = np.linalg.norm(us[i].d.site("ee").xpos - us[i].goal)
            u = us[i]
            u.m.geom_rgba[goal_geom[i]] = [0.2, 0.9, 0.2, 0.6]
        st["steps"] = 0
        st["end_time"] = None
        clear_figure(fig, xrange=(0, 5))
        set_hline(fig, nline, 0, 5, 1.0, "1 cm = success")

    def step_all():
        st["steps"] += 1
        for i, (e, (label, policy)) in enumerate(zip(envs, arms)):
            if st["done"][i]:
                continue
            a = policy(st["obs"][i], st["det"])
            st["obs"][i], _, term, trunc, info = e.step(a)
            st["dist"][i] = info["dist"]
            add_point(fig, i, us[i].d.time, min(info["dist"] * 100, 20.0))
            if term or trunc:
                st["done"][i] = True
                st["result"][i] = (f"REACHED at {us[i].d.time:.2f} s" if term
                                   else f"missed, {info['dist'] * 100:.1f} cm")
                key = (cond_names[st["cond"]], i)
                s = stats.setdefault(key, [0, 0])
                s[0] += int(term)
                s[1] += 1
                if term:   # the goal lights up gold
                    us[i].m.geom_rgba[goal_geom[i]] = [1.0, 0.8, 0.1, 0.9]
        if all(st["done"]):
            st["end_time"] = time.perf_counter()

    def panel():
        cond = cond_names[st["cond"]]
        num = (f"  (key {st['cond'] + 1} of 1-{len(cond_names)})"
               if len(cond_names) > 1 else "")
        labels = [f"condition: {cond}{num}",
                  "policy: " + ("deterministic (mean action)" if st["det"]
                                else "sampled actions"),
                  f"episode seed {st['seed']},  t = {us[0].d.time:.2f} s"]
        values = ["", "", ""]
        for i, (label, _) in enumerate(arms):
            s = stats.get((cond, i), [0, 0])
            rate = f"{s[0] / s[1] * 100:.0f}%" if s[1] else "-"
            labels.append(f"{label}")
            values.append(f"reached {s[0]}/{s[1]} ({rate})   "
                          f"now {st['dist'][i] * 100:5.1f} cm  {st['result'][i]}")
        return "\n".join(labels), "\n".join(values)

    set_condition(0)
    with launch(m0, us[0].d, keys, distance=2.0 + 0.9 * (len(arms) - 1),
                elevation=-20, azimuth=150 + 15 * (len(arms) > 1),
                lookat=[0.3, -spacing * (len(arms) - 1) / 2,
                        0.3 - 0.15 * (len(arms) > 1)]) as v:
        with v.lock():
            reset()
        while v.is_running():
            frame_start = time.perf_counter()
            for code in keys.take_keys():
                if code == ord("D"):
                    st["det"] = not st["det"]
                else:
                    set_condition(code - ord("1"))
                keys.reset = True
            if keys.take_reset():
                st["seed"] += 1
                with v.lock():
                    reset()
            elif (st["end_time"] is not None and not keys.paused
                  and time.perf_counter() - st["end_time"] > 0.8):
                st["seed"] += 1
                with v.lock():
                    reset()
            if st["end_time"] is None:
                for _ in range(keys.steps(1)):
                    with v.lock():
                        step_all()
                    if st["end_time"] is not None:
                        break
            with v.lock():
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                for i, u in enumerate(us):
                    if i > 0:
                        add_world(scn, v.opt, v.perturb, u.m, u.d, offsets[i],
                                  cat=mujoco.mjtCatBit.mjCAT_ALL)
                        add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.08, 0.05, 0],
                                 offsets[i] + [0, 0, 0.05], [0.3, 0.3, 0.3, 1])
                    add_line(scn, u.d.site("ee").xpos + offsets[i],
                             u.goal + offsets[i], [1, 1, 1, 0.5])
            v.sync()

            extra = [("D", "deterministic / sampled")]
            if len(cond_names) > 1:
                extra.insert(0, (f"1 - {len(cond_names)}", "test condition"))
            labels, values = key_help(keys, extra, step="one policy step (20 ms)",
                                      reset="next episode (new goal)")
            top = panel()
            if title:
                top = (title + "\n" + top[0], "\n" + top[1])
            show_overlays(v, [(GRID.mjGRID_TOPLEFT, *top),
                              (GRID.mjGRID_BOTTOMLEFT, labels, values)], [fig])
            pace(frame_start, 0.02 / speed)
    for e in envs:
        e.close()
    return stats


# --------------------------------------------------------------------------
# Labels on saved video frames and pictures (no window needed)
# --------------------------------------------------------------------------
def font(size, bold=False):
    """DejaVu Sans from matplotlib, so no system fonts are needed."""
    from pathlib import Path

    import matplotlib
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def text(draw, xy, s, fnt, fill=(30, 30, 30), anchor="la", box=(255, 255, 255)):
    """Text on a rounded box (white by default), readable over the scene."""
    x0, y0, x1, y1 = draw.textbbox(xy, s, font=fnt, anchor=anchor)
    draw.rounded_rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), radius=6, fill=box)
    draw.text(xy, s, font=fnt, fill=fill, anchor=anchor)


# --------------------------------------------------------------------------
# Closing the window: let it finish before the script goes on or exits
# --------------------------------------------------------------------------
def _close_waits_for_window():
    """Make viewer.close() (also run at the end of `with launch_passive(...)`)
    wait until the window has really gone. The window lives on a background
    thread that is still tearing itself down when the loop ends; a script
    that exits meanwhile races with it (glfw.terminate at exit), and the
    process crashes, so Windows takes a few seconds to close it."""
    try:
        import mujoco.viewer as mv
    except Exception:          # no display libraries: no viewer to fix
        return
    if getattr(mv.Handle.close, "waits_for_window", False):
        return                 # another helper module did it already
    close = mv.Handle.close

    def close_and_wait(self, timeout=5.0):
        close(self)
        me = threading.current_thread()
        if getattr(me, "_target", None) is mv._launch_internal:
            return             # called from the window thread (key callback)
        end = time.perf_counter() + timeout
        while self._sim() is not None and time.perf_counter() < end:
            time.sleep(0.005)

    close_and_wait.waits_for_window = True
    mv.Handle.close = close_and_wait


_close_waits_for_window()
