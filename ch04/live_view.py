"""Helper for Lecture 4: the live viewer window used by the numbered scripts.

Not a lecture script; scripts 01-12 import it. It wraps
mujoco.viewer.launch_passive with what every script needs:

  - keys: Space pauses / resumes, Right arrow advances one tick while paused,
    Backspace restarts the experiment (plus per-script extra keys),
  - text panels and a key-help panel (v.set_texts),
  - small live plots (MjvFigure) and images stacked on the right (v.set_figures,
    v.set_images), each about 1/4 of the window,
  - extra worlds (other mjData, shifted sideways) and markers drawn into
    v.user_scn,
  - real-time pacing with an optional slow-motion factor.

Two rules learned the hard way (see Lecture 1):
  * v.set_texts / v.set_figures / v.set_images are called OUTSIDE v.lock():
    they wait for the render thread, which needs the same lock (deadlock).
  * figure rectangles add the viewport origin (vp.left, vp.bottom).
"""

import threading
import time

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos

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


# Colours for the worlds / lines of one plot (red, blue, green, gold, purple).
COLORS = [(0.85, 0.25, 0.2), (0.2, 0.5, 0.95), (0.25, 0.75, 0.3),
          (0.95, 0.7, 0.1), (0.65, 0.35, 0.85), (0.3, 0.8, 0.8),
          (0.95, 0.5, 0.7), (0.6, 0.6, 0.6)]


# --------------------------------------------------------------------------
# Live plots
# --------------------------------------------------------------------------
def make_figure(title, xrange, yrange, lines=(), xlabel="",
                xformat="%.1f", yformat="%.1f"):
    """A semi-transparent MjvFigure with fixed axes. lines: [(name, rgb)].

    The x axis is time [s] unless xlabel says otherwise. At 1/4 of the window
    the legend has room for about two lines; plots with more lines use the
    colours of the worlds in the scene.
    """
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.gridsize[:] = [4, 3]
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = 0
    fig.flg_legend = 1 if lines else 0
    fig.figurergba[3] = 0.6
    fig.xformat = xformat              # the default "%.0f" rounds the ticks
    fig.yformat = yformat
    # room for the widest y tick label (the default "XXX" cuts off "-0.5")
    fig.minwidth = "X" * max(len(yformat % v) for v in yrange)
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb
    return fig


def add_point(fig, line, x, y):
    """Append (x, y) to a line. When the line is full, drop the oldest point."""
    n = fig.linepnt[line]
    cap = fig.linedata.shape[1] // 2
    if n >= cap:
        fig.linedata[line, :-2] = fig.linedata[line, 2:].copy()
        n = cap - 1
    fig.linedata[line, 2 * n] = x
    fig.linedata[line, 2 * n + 1] = y
    fig.linepnt[line] = n + 1


def set_line(fig, line, xs, ys):
    """Replace a whole line (e.g. a reference curve)."""
    n = min(len(xs), fig.linedata.shape[1] // 2)
    fig.linedata[line, 0:2 * n:2] = xs[:n]
    fig.linedata[line, 1:2 * n:2] = ys[:n]
    fig.linepnt[line] = n


def page(fig, t, keep=()):
    """For runs without an end: when t leaves the x range, move the range on
    by its width and empty the lines (like turning a page)."""
    lo, hi = fig.range[0]
    if t > hi:
        width = hi - lo
        k = np.floor((t - lo) / width)
        fig.range[0] = [lo + k * width, hi + k * width]
        clear(fig, keep=keep)


def clear(*figs, keep=()):
    """Empty every line of the figures, except the line indices in keep."""
    for fig in figs:
        for i in range(fig.linepnt.shape[0]):
            if i not in keep:
                fig.linepnt[i] = 0


# --------------------------------------------------------------------------
# Geoms in v.user_scn
# --------------------------------------------------------------------------
def _next(scn):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    return g


def add_world(scn, m, d, opt, pert, offset=(0, 0, 0), rgba=None):
    """Draw another mjData (of a model with the same meshes) into scn,
    shifted by offset and optionally recoloured (rgb or rgba)."""
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    off = np.asarray(offset, dtype=float)
    for i in range(start, scn.ngeom):
        g = scn.geoms[i]
        g.pos[:] = g.pos + off
        if rgba is not None:
            g.rgba[:len(rgba)] = rgba


def add_sphere(scn, pos, radius, rgba, label=""):
    g = _next(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0], dtype=float),
                        np.asarray(pos, dtype=float), np.eye(3).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    if label:
        g.label = label


def add_box(scn, pos, half_sizes, rgba, mat=None):
    g = _next(scn)
    if g is None:
        return
    mat = np.eye(3).flatten() if mat is None else np.asarray(mat).flatten()
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX,
                        np.asarray(half_sizes, dtype=float),
                        np.asarray(pos, dtype=float), mat,
                        np.asarray(rgba, dtype=np.float32))


def add_label(scn, pos, text, rgba=(1, 1, 1, 0)):
    """A text label at pos (an invisible tiny sphere that carries the label)."""
    add_sphere(scn, pos, 0.001, rgba, label=text)


def add_segment(scn, p0, p1, rgba, radius=0.004):
    """A capsule from p0 to p1 (visible from any distance, unlike lines)."""
    if np.linalg.norm(np.subtract(p1, p0)) < 1e-9:
        return
    g = _next(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))


def add_arrow(scn, p0, p1, rgba, radius=0.008):
    if np.linalg.norm(np.subtract(p1, p0)) < 1e-9:
        return
    g = _next(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                        np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, radius,
                         np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))


def add_polyline(scn, points, rgba, radius=0.003):
    for p0, p1 in zip(points[:-1], points[1:]):
        add_segment(scn, p0, p1, rgba, radius)


# --------------------------------------------------------------------------
# Keys and the main loop
# --------------------------------------------------------------------------
class Keys:
    """Space / Right / Backspace, plus extra keys {keycode: (label, func)}."""

    def __init__(self, extra=None):
        self.paused = False
        self.single = 0
        self.reset = True                # start with a reset
        self.reset_frames = 0
        self.extra = extra or {}
        self.guard = KeyGuard(self.extra)   # undoes the viewer's own toggles

    def __call__(self, keycode):
        self.guard.note(keycode)
        if keycode == KEY_SPACE:
            self.paused = not self.paused
        elif keycode == KEY_RIGHT and self.paused:
            self.single += 1
        elif keycode == KEY_BACKSPACE:
            # The viewer itself also resets its mjData to qpos0 on Backspace,
            # at a moment we do not control: repeat our reset for a few
            # frames so the experiment's own start state wins.
            self.reset = True
            self.reset_frames = 3
        elif keycode in self.extra:
            self.extra[keycode][1]()


def _resize(img, h, w):
    """Nearest-neighbour resize of an (H, W, 3) uint8 image to (h, w, 3)."""
    rows = (np.arange(h) * img.shape[0] / h).astype(int)
    cols = (np.arange(w) * img.shape[1] / w).astype(int)
    return np.ascontiguousarray(img[rows][:, cols])


def run(m, d, *, tick, reset, sim_dt, speed=1.0, draw=None, panels=None,
        plots=None, keys=None, camera=None, finished=None, step_label=None,
        frame_sim=1 / 60):
    """Run a passive viewer until its window is closed.

    tick()      advance the experiment by sim_dt seconds (all worlds)
    reset()     restart the experiment (called at start and on Backspace)
    draw(scn)   add geoms to the user scene (called inside v.lock())
    panels()    -> [(gridpos, left_text, right_text)]
    plots()     -> [MjvFigure | image array | (item, height_fraction)],
                   stacked bottom-up on the right, 1/4 of the window wide
                   (default height: 1/3 of the window, less if there are
                   more than 2 items)
    camera(cam) set the initial camera
    finished()  -> True when the experiment is over (stepping stops)
    """
    import mujoco.viewer

    keys = keys or Keys()
    n_frame = max(1, int(round(frame_sim * speed / sim_dt)))
    frame_wall = n_frame * sim_dt / speed
    step_label = step_label or f"+{sim_dt * 1e3:g} ms (when paused)"

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        if camera is not None:
            camera(v.cam)
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset or keys.reset_frames > 0:
                keys.reset = False
                keys.reset_frames = max(0, keys.reset_frames - 1)
                with v.lock():
                    reset()
            done = finished() if finished is not None else False
            if not keys.paused and not done:
                for _ in range(n_frame):
                    tick()
                    if finished is not None and finished():
                        break
            while keys.single > 0:
                keys.single -= 1
                tick()

            with v.lock():
                keys.guard.apply(v)
                v.user_scn.ngeom = 0
                if draw is not None:
                    draw(v.user_scn)
            v.sync()

            # Overlays: OUTSIDE v.lock() (inside it the viewer freezes).
            if finished is not None and finished():
                status = "finished: Backspace to replay"
            elif keys.paused:
                status = "PAUSED"
            else:
                status = "running" + (f" {speed:g}x" if speed != 1 else "")
            left = ["Space", "Right arrow", "Backspace"]
            right = [status, step_label, "restart"]
            for _, (label, _f) in keys.extra.items():
                k, _, what = label.partition(":")
                left.append(k.strip())
                right.append(what.strip())
            texts = [(FONT, g, l, r) for g, l, r in (panels() if panels else [])]
            texts.append((FONT, GRID.mjGRID_BOTTOMLEFT, "\n".join(left),
                          "\n".join(right)))
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts(texts)

            vp = v.viewport
            if plots is not None and vp is not None and vp.width > 0:
                figs, imgs = [], []
                w = vp.width // 4
                y = vp.bottom
                items = plots()
                for item in items:
                    frac = min(1 / 3, 0.9 / max(len(items), 1))
                    if isinstance(item, tuple):
                        item, frac = item
                    h = int(vp.height * frac)
                    rect = mujoco.MjrRect(vp.left + vp.width - w, y, w, h)
                    y += h
                    if isinstance(item, np.ndarray):
                        imgs.append((rect, _resize(item, h, w)))
                    else:
                        figs.append((rect, item))
                if figs:
                    if not v.is_running():   # window closed: the call would wait forever
                        break
                    v.set_figures(figs)
                if imgs:
                    if not v.is_running():   # window closed: the call would wait forever
                        break
                    v.set_images(imgs)

            remaining = frame_wall - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def show_matplotlib(show):
    """Open the pending matplotlib figures in a window if show is True."""
    if show:
        import matplotlib.pyplot as plt
        plt.show()


# ==========================================================================
# Videos for the slides (no window needed: MUJOCO_GL=egl on servers)
# ==========================================================================
def studio(spec):
    """A light gradient sky, a brighter headlight and a 1280 x 720 buffer."""
    spec.add_texture(name="video_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]


def font(size, bold=False):
    """DejaVu Sans from matplotlib, so no system fonts are needed."""
    import matplotlib
    from pathlib import Path
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def text(draw, xy, s, fnt, fill=(30, 30, 30), anchor="la"):
    """Text on a white rounded box, readable over the scene."""
    x0, y0, x1, y1 = draw.textbbox(xy, s, font=fnt, anchor=anchor)
    draw.rounded_rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), radius=6, fill=(255, 255, 255))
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
