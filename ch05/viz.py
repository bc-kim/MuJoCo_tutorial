"""Small drawing helpers for the Lecture 5 viewer windows.

The scripts in this folder print their results to the terminal and then open
a MuJoCo viewer (mujoco.viewer.launch_passive) that shows the same idea. The
pieces they share are here:

  Keys            Space / Right arrow / Backspace (+ extra keys) -> flags
  make_figure()   a live MjvFigure plot; add_point() appends to it
  overlay()       text panels and figures (call OUTSIDE v.lock(), see below)
  add_arrow(), add_sphere(), add_line(), add_frame(), add_ellipsoid(),
  add_ghost()     custom geoms drawn into v.user_scn
  pace()          sleep so that a frame lasts dt seconds of wall time

Two rules that are easy to get wrong:
  * v.set_texts() and v.set_figures() wait for the render thread, which needs
    the viewer lock. Called inside `with v.lock():` they freeze the window.
  * Figure rectangles are in window pixels: add the viewport origin
    (vp.left, vp.bottom), which moves when a side UI panel is shown.
"""

import threading
import time

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE, KEY_ENTER = 32, 262, 259, 257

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


def key(ch):
    """GLFW key code of a letter or digit, e.g. key("1"), key("P")."""
    return ord(ch.upper())


class Keys:
    """key_callback for launch_passive.

    Space toggles `paused`, Right arrow (only while paused) adds one to
    `single`, Backspace sets `reset`. `extra` maps other key codes to
    functions called with no arguments. The callback runs on the viewer's
    thread, so it only sets flags; the main loop acts on them.
    """

    def __init__(self, extra=None, paused=False):
        self.paused = paused
        self.single = 0
        self.reset = False
        self.extra = dict(extra or {})
        self._guard = KeyGuard(self.extra)

    def guard(self, v):
        """Undo the viewer's own flag / geom-group toggle for our keys.

        Call it every frame inside v.lock() (see KeyGuard).
        """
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
            self.extra[keycode]()

    def take_reset(self):
        r, self.reset = self.reset, False
        return r

    def take_single(self):
        """Number of single steps requested since the last call."""
        n, self.single = self.single, 0
        return n


def help_panel(status, rows):
    """(left, right) text of a key-help panel: rows = [(key, action), ...]."""
    left = ["keys"] + [k for k, _ in rows]
    right = [status] + [a for _, a in rows]
    return "\n".join(left), "\n".join(right)


# --------------------------------------------------------------------------
# Live plots
# --------------------------------------------------------------------------
def make_figure(title, xlabel, xrange, yrange, lines=(), xformat="%.1f",
                yformat="%.1f", legend=True, grid=(3, 3)):
    """An MjvFigure with fixed axes. lines = [(name, (r, g, b)), ...]."""
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.gridsize[:] = grid              # number of ticks on x and y
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = 0
    fig.flg_legend = int(legend and len(lines) > 0)
    fig.figurergba[3] = 0.6             # semi-transparent background
    fig.xformat = xformat               # default "%.0f" rounds the ticks
    fig.yformat = yformat
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb
    return fig


def add_point(fig, line, x, y):
    """Append (x, y) to a line; silently stops when the line is full."""
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[line, 2 * n] = x
        fig.linedata[line, 2 * n + 1] = y
        fig.linepnt[line] = n + 1


def set_line(fig, line, xs, ys):
    """Replace a whole line."""
    n = min(len(xs), fig.linedata.shape[1] // 2)
    fig.linedata[line, 0:2 * n:2] = xs[:n]
    fig.linedata[line, 1:2 * n:2] = ys[:n]
    fig.linepnt[line] = n


class Scope:
    """Rolling time plot: keeps the last `window` seconds of each line."""

    def __init__(self, fig, window, nlines=1):
        self.fig, self.window = fig, window
        self.t = [[] for _ in range(nlines)]
        self.y = [[] for _ in range(nlines)]

    def add(self, line, t, y):
        self.t[line].append(t)
        self.y[line].append(y)

    def clear(self):
        for a in self.t + self.y:
            a.clear()

    def update(self):
        t_end = max([ts[-1] for ts in self.t if ts], default=0.0)
        t_start = max(0.0, t_end - self.window)
        self.fig.range[0] = [t_start, t_start + self.window]
        for i, (ts, ys) in enumerate(zip(self.t, self.y)):
            while ts and ts[0] < t_start:
                ts.pop(0)
                ys.pop(0)
            set_line(self.fig, i, ts, ys)


def clear(*figs):
    for f in figs:
        f.linepnt[:] = 0


# --------------------------------------------------------------------------
# Overlays (call OUTSIDE v.lock())
# --------------------------------------------------------------------------
_GRID = {"topleft": mujoco.mjtGridPos.mjGRID_TOPLEFT,
         "topright": mujoco.mjtGridPos.mjGRID_TOPRIGHT,
         "bottomleft": mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
         "bottomright": mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT}


def overlay(v, texts, figures=(), fig_w=0.25, fig_h=0.25):
    """Text panels and a column of figures at the bottom right.

    texts:   [(where, left, right), ...], where in _GRID's keys
    figures: MjvFigures, stacked upward from the bottom-right corner, each
             fig_w x fig_h of the viewport.
    """
    font = mujoco.mjtFontScale.mjFONTSCALE_150
    if not v.is_running():   # window closed: the call would wait forever
        return
    v.set_texts([(font, _GRID[w], a, b) for w, a, b in texts])
    vp = v.viewport
    if figures and vp is not None and vp.width > 0:
        w, h = int(vp.width * fig_w), int(vp.height * fig_h)
        x = vp.left + vp.width - w
        if not v.is_running():   # window closed: the call would wait forever
            return
        v.set_figures([(mujoco.MjrRect(x, vp.bottom + i * h, w, h), f)
                       for i, f in enumerate(figures)])


def pace(frame_start, dt):
    """Sleep for the rest of a frame of dt seconds (wall time)."""
    remaining = dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


# --------------------------------------------------------------------------
# Custom geoms in v.user_scn (reset scn.ngeom = 0 every frame)
# --------------------------------------------------------------------------
_Z3, _Z9 = np.zeros(3), np.zeros(9)


def _new(scn):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    return g


def _rgba(c):
    return np.asarray(c, dtype=np.float32)


def add_sphere(scn, pos, radius, rgba):
    g = _new(scn)
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([radius, 0, 0]), np.asarray(pos, float),
                            np.eye(3).flatten(), _rgba(rgba))
    return g


def add_box(scn, pos, half, rgba, mat=None):
    g = _new(scn)
    if g is not None:
        mat = np.eye(3) if mat is None else np.asarray(mat).reshape(3, 3)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX,
                            np.asarray(half, float), np.asarray(pos, float),
                            mat.flatten(), _rgba(rgba))
    return g


def _connector(scn, kind, p0, p1, width, rgba):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if np.linalg.norm(p1 - p0) < 1e-9:
        return None
    g = _new(scn)
    if g is not None:
        mujoco.mjv_initGeom(g, kind, _Z3, _Z3, _Z9, _rgba(rgba))
        mujoco.mjv_connector(g, kind, width, p0, p1)
    return g


def add_arrow(scn, p0, p1, width, rgba):
    """3-D arrow from p0 to p1 (width = shaft radius in m)."""
    return _connector(scn, mujoco.mjtGeom.mjGEOM_ARROW, p0, p1, width, rgba)


def add_line(scn, p0, p1, width, rgba):
    """Line segment, width in pixels."""
    return _connector(scn, mujoco.mjtGeom.mjGEOM_LINE, p0, p1, width, rgba)


def add_capsule(scn, p0, p1, radius, rgba):
    return _connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, p0, p1, radius,
                      rgba)


def add_polyline(scn, pts, width, rgba):
    for a, b in zip(pts[:-1], pts[1:]):
        add_line(scn, a, b, width, rgba)


def add_frame(scn, pos, mat, length=0.1, width=0.004, alpha=1.0):
    """Coordinate frame: x red, y green, z blue."""
    R = np.asarray(mat).reshape(3, 3)
    for i, rgb in enumerate([(0.9, 0.15, 0.15), (0.15, 0.8, 0.15),
                             (0.2, 0.35, 1.0)]):
        add_arrow(scn, pos, np.asarray(pos) + length * R[:, i], width,
                  (*rgb, alpha))


def add_ellipsoid(scn, pos, mat, radii, rgba):
    g = _new(scn)
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                            np.maximum(np.asarray(radii, float), 1e-4),
                            np.asarray(pos, float),
                            np.asarray(mat, float).reshape(9), _rgba(rgba))
    return g


def add_label(scn, pos, text, rgba=(1, 1, 1, 1)):
    """A text label in 3-D (an invisible tiny sphere with a label)."""
    g = add_sphere(scn, pos, 0.001, (*rgba[:3], 0.0))
    if g is not None:
        g.label = text
    return g


def add_ghost(scn, m, d, opt, pert, rgba, offset=None,
              cat=mujoco.mjtCatBit.mjCAT_DYNAMIC, skip_bodies=("box",)):
    """Draw the geoms of (m, d) into scn in one colour, optionally shifted.

    Used for a second robot pose (an IK answer, another world) next to the
    one the viewer shows. Geoms of the bodies in skip_bodies are made
    invisible (rgba None keeps the model colours).
    """
    skip = {m.body(b).id for b in skip_bodies
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0}
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, cat, scn)
    for i in range(start, scn.ngeom):
        g = scn.geoms[i]
        hidden = (g.objtype == mujoco.mjtObj.mjOBJ_GEOM
                  and m.geom_bodyid[g.objid] in skip)
        if hidden:
            g.rgba[3] = 0.0
        elif rgba is not None:
            g.rgba[:] = rgba
        if offset is not None:
            g.pos[:] = g.pos + offset
        g.segid = -1
        g.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN   # not selectable


# ==========================================================================
# Pictures and videos for the slides (no window: MUJOCO_GL=egl on servers)
# ==========================================================================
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
