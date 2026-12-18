"""Small helpers shared by the Lecture 3 viewer windows.

The numbered scripts print their results to the terminal first. Most of them
then open a MuJoCo viewer that shows the same experiment live: several
simulations side by side, text panels and small plots. The code that is the
same in every script (key handling, plots, drawing extra worlds) lives here,
so that each script only contains its own experiment.

  World        one extra simulation (its own mjModel and mjData), shifted
               sideways and drawn into the viewer's scene with mjv_addGeoms
  run_viewer   the viewer loop: keys, real-time pacing, panels and plots
  make_figure  a live MjvFigure (line plot) for the viewer

Keys in every viewer:  Space = pause / resume,  Right arrow = one step while
paused,  Backspace = start again.  Tab / Shift+Tab show MuJoCo's side menus.

Two rules learned the hard way (see Lecture 1):
  - set_texts / set_figures are called OUTSIDE `with v.lock():`. They wait for
    the render thread, which needs the same lock: inside it, the window freezes.
  - figure rectangles are offset by the viewport origin (vp.left, vp.bottom).
"""

import threading
import time
from pathlib import Path

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos
CAT_ALL = (mujoco.mjtCatBit.mjCAT_STATIC | mujoco.mjtCatBit.mjCAT_DYNAMIC
           | mujoco.mjtCatBit.mjCAT_DECOR)
CONTACT_FLAGS = (mujoco.mjtVisFlag.mjVIS_CONTACTPOINT,
                 mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)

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


# A plain stage for scripts whose experiments are all drawn as extra worlds:
# a light and a floor, nothing that moves.
STAGE_XML = """
<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".35 .37 .4"
             rgb2=".28 .3 .33" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0 -1 4" dir="0 0.25 -1" directional="true"/>
    <geom name="stage_floor" type="plane" size="{sx} {sy} 0.1" pos="{cx} {cy} {z}"
          material="grid"/>
  </worldbody>
</mujoco>"""


def stage_model(size=(3, 3), center=(0, 0), z=0.0):
    """A model with only a floor, used as the viewer's own (primary) model."""
    return mujoco.MjModel.from_xml_string(STAGE_XML.format(
        sx=size[0], sy=size[1], cx=center[0], cy=center[1], z=z))


# --------------------------------------------------------------------------
# Live plots
# --------------------------------------------------------------------------
def make_figure(title, xrange, yrange, lines, xlabel="time [s]",
                xformat="%.1f", yformat="%.1f", legend=True):
    """An MjvFigure with fixed axes. lines: list of (name, rgb)."""
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.flg_legend = int(legend)
    fig.gridsize[:] = [5, 5]
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = 0                # keep the axes fixed
    fig.figurergba[3] = 0.6           # semi-transparent background
    fig.xformat = xformat             # the default "%.0f" rounds the ticks
    fig.yformat = yformat
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb
    return fig


def add_point(fig, line, x, y):
    """Append one point to a line (ignored once the line is full)."""
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2 and np.isfinite(y):
        fig.linedata[line, 2 * n] = x
        fig.linedata[line, 2 * n + 1] = y
        fig.linepnt[line] = n + 1


def clear_figure(fig):
    fig.linepnt[:] = 0


# --------------------------------------------------------------------------
# Custom geoms in v.user_scn
# --------------------------------------------------------------------------
def add_geom(scn, gtype, size, pos, rgba, mat=None, label=""):
    """Add one decoration geom to a scene; returns it (or None if full)."""
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float),
                        np.asarray(pos, float),
                        np.eye(3).flatten() if mat is None else np.asarray(mat, float),
                        np.asarray(rgba, np.float32))
    g.label = label
    scn.ngeom += 1
    return g


def add_label(scn, pos, text, rgba=(1, 1, 1, 1)):
    """A text label in 3D (attached to a tiny sphere)."""
    return add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], pos,
                    rgba, label=text)


def add_connector(scn, p1, p2, rgba, width=0.004,
                  gtype=mujoco.mjtGeom.mjGEOM_CAPSULE):
    """A capsule (or arrow, line) from p1 to p2."""
    g = add_geom(scn, gtype, [0, 0, 0], [0, 0, 0], rgba)
    if g is not None:
        mujoco.mjv_connector(g, gtype, width, np.asarray(p1, float),
                             np.asarray(p2, float))
    return g


# --------------------------------------------------------------------------
# Extra worlds
# --------------------------------------------------------------------------
def shift_model(m, offset, hide_planes=False):
    """Move a whole model sideways, so several can be drawn next to each other.

    Bodies attached to the world move with body_pos; free bodies get their
    position from qpos, so we shift their entries in qpos0 (used by
    mj_resetData) and in every keyframe. Static geoms of the world body move
    with geom_pos. hide_planes puts ground planes in geom group 5, which the
    viewer does not draw, so they do not cover the stage floor."""
    off = np.asarray(offset, float)
    for b in range(1, m.nbody):
        if m.body_parentid[b] != 0:
            continue
        j = m.body_jntadr[b]
        if m.body_jntnum[b] > 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            m.qpos0[a:a + 3] += off
            if m.nkey:
                m.key_qpos[:, a:a + 3] += off
        else:
            m.body_pos[b] += off
    for g in np.flatnonzero(m.geom_bodyid == 0):
        m.geom_pos[g] += off
        if hide_planes and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_group[g] = 5
    for s in np.flatnonzero(m.site_bodyid == 0):
        m.site_pos[s] += off


class World:
    """One simulation of its own, drawn next to the others in one viewer.

    Each world has its own mjModel, so it can have its own time step,
    integrator, solver or contact parameters. `t` is the world's own clock:
    MuJoCo resets d.time when it detects a blow-up, `t` keeps counting.
    When a world diverges (bad acceleration warning, NaN, or flying far away)
    it is frozen at its last good state and `failed` says when."""

    def __init__(self, m, name, offset=(0, 0, 0), rgb=None, key=None,
                 init=None, hide_planes=False, label_pos=None,
                 blowup=50.0):
        self.m, self.name, self.rgb, self.key, self.init = m, name, rgb, key, init
        self.offset = np.asarray(offset, float)
        shift_model(m, self.offset, hide_planes)
        self.d = mujoco.MjData(m)
        self.h = m.opt.timestep
        self.label_pos = (None if label_pos is None
                          else np.asarray(label_pos, float) + self.offset)
        self.blowup = blowup
        self.reset()

    def reset(self):
        if self.key is None:
            mujoco.mj_resetData(self.m, self.d)
        else:
            mujoco.mj_resetDataKeyframe(self.m, self.d, self.key)
        if self.init is not None:
            self.init(self)
        mujoco.mj_forward(self.m, self.d)
        self.t, self.nsteps, self.failed = 0.0, 0, None
        self._good = (self.d.qpos.copy(), self.d.qvel.copy())

    def step(self):
        if self.failed:
            return
        mujoco.mj_step(self.m, self.d)
        self.t += self.h
        self.nsteps += 1
        q = self.d.qpos
        why = None
        if self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            why = "blew up"                   # MuJoCo reset the state
        elif not np.all(np.isfinite(q)):
            why = "NaN"
        elif np.abs(q).max() > self.blowup:
            why = f"flew > {self.blowup:g} m"
        if why:
            self.failed = f"{why} at t = {self.t:.2f} s"
            # freeze at the last good state, so it stays visible
            self.d.qpos[:], self.d.qvel[:] = self._good
            mujoco.mj_forward(self.m, self.d)
        elif self.nsteps % 10 == 0:
            self._good = (q.copy(), self.d.qvel.copy())

    def advance_to(self, t):
        """Step until the world's clock is as close as possible to t."""
        while not self.failed and self.t + 0.5 * self.h <= t:
            self.step()

    def draw(self, scn, opt, pert, catmask=CAT_ALL, tint=None):
        start = scn.ngeom
        mujoco.mjv_addGeoms(self.m, self.d, opt, pert, catmask, scn)
        if tint is not None:
            for g in range(start, scn.ngeom):
                if scn.geoms[g].category == mujoco.mjtCatBit.mjCAT_DYNAMIC:
                    scn.geoms[g].rgba[:len(tint)] = tint
        if self.label_pos is not None:
            text = self.name + ("  [" + self.failed + "]" if self.failed else "")
            add_label(scn, self.label_pos, text,
                      (1, 0.3, 0.3, 1) if self.failed else (1, 1, 1, 1))


# --------------------------------------------------------------------------
# The viewer loop
# --------------------------------------------------------------------------
def key_help(status, single="one step (when paused)", extra=()):
    """Bottom-left panel: key help, with the run status."""
    left = ["Space", "Right arrow", "Backspace"] if single else ["Space", "Backspace"]
    right = [status, single, "start again"] if single else [status, "start again"]
    for k, text in extra:
        left.append(k)
        right.append(text)
    left.append("Close window")
    right.append("continue the script")
    return "\n".join(left), "\n".join(right)


def figure_rects(vp, figs):
    """Place up to 4 figures in the bottom-right corner, each 1/4 of the
    window wide and 1/4 high: side by side, then a second row above."""
    w, h = vp.width // 4, vp.height // 4
    out = []
    for i, f in enumerate(figs):
        col, row = 1 - i % 2, i // 2          # first figure bottom-left of the pair
        if len(figs) == 1:
            col = 0
        x = vp.left + vp.width - (col + 1) * w
        y = vp.bottom + (len(figs) - 1) // 2 * h - row * h
        out.append((mujoco.MjrRect(x, y, w, h), f))
    return out


def run_viewer(m, d, *, advance, reset, single=None, draw=None, panels=None,
               figures=None, cam=None, contacts=False, speed=1.0,
               frame_dt=1 / 60, status=None, extra_keys=None, setup=None,
               start_paused=False, single_help="one step (when paused)"):
    """Run a passive viewer until the window is closed.

    advance(sim_dt)  advance the simulation(s) by sim_dt of simulated time
    reset()          start again (called with the viewer locked)
    single()         one time step, for the Right arrow (None: key unused)
    draw(scn, opt, pert)  add extra worlds / geoms to v.user_scn
    panels()         list of (gridpos, left text, right text)
    figures()        list of up to 4 MjvFigure, in the bottom-right corner
    status()         optional text replacing "running" (e.g. "finished")
    extra_keys       {keycode: (key name, help text, function)}
    setup(v)         called once, with the viewer locked (camera, flags)
    start_paused     start in the paused state (Right arrow steps)
    single_help      key-help text for the Right arrow
    """
    import mujoco.viewer

    extra_keys = extra_keys or {}
    pressed = []                      # filled by the viewer thread
    guard = KeyGuard(extra_keys)      # undoes the viewer's own toggles
    state = {"paused": start_paused}
    mujoco.mj_forward(m, d)           # poses of the viewer's own model

    def on_key(key):                  # runs on the viewer thread
        guard.note(key)
        pressed.append(key)

    with mujoco.viewer.launch_passive(m, d, key_callback=on_key,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        with v.lock():
            if cam:
                for k, val in cam.items():
                    if k == "lookat":
                        v.cam.lookat[:] = val
                    else:
                        setattr(v.cam, k, val)
            for flag in (CONTACT_FLAGS if contacts else ()):
                v.opt.flags[flag] = True
            if setup is not None:
                setup(v)
            reset()
        while v.is_running():
            frame_start = time.perf_counter()
            nsingle, do_reset = 0, False
            while pressed:
                key = pressed.pop(0)
                if key == KEY_SPACE:
                    state["paused"] = not state["paused"]
                elif key == KEY_RIGHT and state["paused"] and single:
                    nsingle += 1
                elif key == KEY_BACKSPACE:
                    do_reset = True
                elif key in extra_keys:
                    with v.lock():
                        extra_keys[key][2]()
            if do_reset:
                with v.lock():
                    reset()
            if not state["paused"]:
                advance(frame_dt * speed)
            for _ in range(nsingle):
                single()
            with v.lock():
                guard.apply(v)
                v.user_scn.ngeom = 0
                if draw is not None:
                    draw(v.user_scn, v.opt, v.perturb)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            text = "PAUSED" if state["paused"] else f"running {speed:g}x"
            if status is not None and status():
                text = status()
            help_ = key_help(text, single_help if single is not None else None,
                             [(k, h) for k, h, _ in extra_keys.values() if k])
            texts = [(FONT, gp, left, right)
                     for gp, left, right in (panels() if panels else [])]
            texts.append((FONT, GRID.mjGRID_BOTTOMLEFT, *help_))
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts(texts)
            figs = figures() if figures else []
            vp = v.viewport
            if figs and vp is not None and vp.width > 0:
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures(figure_rects(vp, figs))

            remaining = frame_dt - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)



# --------------------------------------------------------------------------
# Videos for the slides (no window: run with MUJOCO_GL=egl on servers)
# --------------------------------------------------------------------------
def studio(spec):
    """A light gradient sky and a 1280 x 720 offscreen buffer, for videos."""
    spec.add_texture(name="video_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]


def lanes_video(path, lanes, seconds, fps=30, footer="", grid=False):
    """Variants side by side in one 1280 x 720 video.

    lanes: list of dicts with
      title       text above the lane
      m, d        the lane's model (built with studio()) and data
      advance(t)  step the lane's simulation to time t
      value()     text under the lane, updated every frame
      cam         an MjvCamera
      decorate(scn)  optional markers
    grid=True puts four lanes in a 2 x 2 grid of 640 x 360 tiles (for motion
    that needs a wide view), with the texts on the tiles.
    """
    import matplotlib
    import mediapy
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    big = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 26)
    mid = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 24)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 20)

    def boxed(draw, xy, text, font, fill, anchor="la"):
        x0, y0, x1, y1 = draw.textbbox(xy, text, font=font, anchor=anchor)
        draw.rounded_rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), radius=6, fill=(255, 255, 255))
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)

    n = len(lanes)
    w = 640 if grid else 1280 // n
    h = 360 if grid else 572
    renderers = [mujoco.Renderer(ln["m"], h - (4 if grid else 0), w - (4 if grid else 6)) for ln in lanes]
    frames = []
    for k in range(int(round(seconds * fps)) + 1):
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for i, (ln, r) in enumerate(zip(lanes, renderers)):
            ln["advance"](k / fps)
            r.update_scene(ln["d"], ln["cam"])
            if ln.get("decorate"):
                ln["decorate"](r.scene)
            if grid:
                x0, y0 = (i % 2) * 640 + 2, (i // 2) * 360 + 2
                canvas.paste(Image.fromarray(r.render()), (x0, y0))
                boxed(draw, (x0 + 14, y0 + 12), ln["title"], big, (40, 40, 40))
                boxed(draw, (x0 + 14, y0 + 342), ln["value"](), mid, (46, 78, 63), anchor="ls")
            else:
                canvas.paste(Image.fromarray(r.render()), (i * w + 3, 62))
                draw.text((i * w + w // 2, 18), ln["title"], font=big, fill=(40, 40, 40), anchor="mt")
                draw.text((i * w + w // 2, 646), ln["value"](), font=mid, fill=(46, 78, 63), anchor="mt")
        if grid:
            boxed(draw, (1266, 14), f"t = {k / fps:.2f} s   {footer}", small, (90, 90, 90), anchor="ra")
        else:
            draw.text((24, 712), f"t = {k / fps:.2f} s   {footer}", font=small, fill=(90, 90, 90),
                      anchor="lb")
        frames.append(np.asarray(canvas))
    for r in renderers:
        r.close()
    frames += [frames[-1]] * fps
    Path(path).parent.mkdir(exist_ok=True)
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(path, frames, fps=fps)
    print(f"Saved {path} ({len(frames)} frames at {fps} Hz)")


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
