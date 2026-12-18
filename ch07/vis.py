"""Small viewer helpers shared by the Lecture 7 scripts (not run on its own).

Every numbered script prints its results to the terminal first and then
opens windows that show the same idea: a MuJoCo viewer and/or a matplotlib
figure. `--no-window` skips all windows.

Viewer conventions (the same as Lecture 1):
  Space        pause / resume
  Right arrow  one step while paused
  Backspace    reset
The scripts step the physics themselves (passive viewer), so these keys are
handled by key_callback, not by the viewer's own simulation loop.

Two rules learned the hard way:
  - v.set_texts() and v.set_figures() wait for the render thread, which needs
    v.lock(). Call them AFTER v.sync(), outside `with v.lock():`, or the
    window freezes (deadlock).
  - Figure rectangles must add the viewport origin (vp.left, vp.bottom).
"""

import threading
import time

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
KEY_UP, KEY_DOWN = 265, 264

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


# Distinct colours for several worlds drawn in one scene.
PALETTE = [(0.85, 0.30, 0.20), (0.20, 0.50, 0.95), (0.25, 0.75, 0.30),
           (0.95, 0.70, 0.15), (0.65, 0.35, 0.85), (0.15, 0.75, 0.80),
           (0.90, 0.45, 0.65), (0.55, 0.55, 0.55), (0.60, 0.40, 0.20)]

FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos


class Keys:
    """key_callback for launch_passive: pause, single step, reset.

    extra: {keycode: function} for script-specific keys (called from the
    viewer's thread, so only set flags there). Call guard(v) once per frame
    inside v.lock() to undo the viewer's own toggles for them (see KeyGuard).
    """

    def __init__(self, extra=None):
        self.paused = False
        self.single = 0
        self.reset = False
        self.extra = extra or {}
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
            self.extra[keycode]()

    def take_reset(self):
        r, self.reset = self.reset, False
        return r

    def n_steps(self, running_steps):
        """How many steps to take this frame: running_steps while running,
        one per Right-arrow press while paused."""
        if not self.paused:
            return running_steps
        n, self.single = self.single, 0
        return n

    def status(self):
        return "PAUSED" if self.paused else "running"


def help_panel(keys, extra=()):
    """(labels, values) for the bottom-left key-help panel.

    extra: more (key, what it does) rows for script-specific keys."""
    rows = [("Space", f"pause / resume  [{keys.status()}]"),
            ("Right arrow", "one step (when paused)"),
            ("Backspace", "reset")] + list(extra)
    return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


def make_figure(title, xlabel="time [s]", xrange=None, yrange=None,
                lines=(), xformat="%.1f", yformat="%.2f"):
    """An MjvFigure for v.set_figures. lines: [(name, rgb), ...]."""
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.flg_legend = 1 if lines else 0
    fig.gridsize[:] = [4, 4]
    fig.figurergba[3] = 0.6            # semi-transparent background
    fig.xformat = xformat              # the default '%.0f' rounds the ticks
    fig.yformat = yformat
    if xrange is not None:
        fig.range[0] = xrange
    if yrange is not None:
        fig.range[1] = yrange
        fig.flg_extend = 0
    else:
        fig.flg_extend = 1
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb
    return fig


def add_point(fig, line, x, y):
    """Append (x, y) to a figure line; scrolls when the line is full."""
    cap = fig.linedata.shape[1] // 2
    n = fig.linepnt[line]
    if n >= cap:                       # drop the oldest point
        fig.linedata[line, :-2] = fig.linedata[line, 2:]
        n = cap - 1
    fig.linedata[line, 2 * n] = x
    fig.linedata[line, 2 * n + 1] = y if np.isfinite(y) else 0.0
    fig.linepnt[line] = n + 1


def scroll_x(fig, t, window):
    """Fixed-width time axis that follows t (for long-running views)."""
    lo = max(0.0, t - window)
    fig.range[0] = [lo, lo + window]


def clear(fig):
    fig.linepnt[:] = 0


def add_world(scn, m, d, opt, pert, offset=(0, 0, 0), rgba=None,
              catmask=mujoco.mjtCatBit.mjCAT_DYNAMIC, skip_planes=True):
    """Draw another world (its own mjModel/mjData) into the viewer's user_scn.

    offset shifts every geom, so worlds that start at the same place can be
    shown side by side without touching their state. rgba (optional) tints
    them (alpha < 1 makes a ghost)."""
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, catmask, scn)
    off = np.asarray(offset, dtype=float)
    for i in range(start, scn.ngeom):
        g = scn.geoms[i]
        if skip_planes and g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.pos[2] -= 1e3           # hide extra floors (no z-fighting)
            continue
        g.pos[:] += off
        if rgba is not None:
            g.rgba[:len(rgba)] = rgba


def add_label(scn, pos, text, rgba=(1, 1, 1, 1)):
    """A text label floating at pos (world coordinates)."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.full(3, 0.1),
                        np.asarray(pos, dtype=float), np.eye(3).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    g.label = text[:99]
    scn.ngeom += 1


def add_marker(scn, gtype, size, pos, rgba, mat=None):
    """A custom geom (sphere, box, capsule, ...) via mjv_initGeom."""
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype,
                        np.asarray(size, dtype=float),
                        np.asarray(pos, dtype=float),
                        np.eye(3).flatten() if mat is None
                        else np.asarray(mat, dtype=float).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1


def add_arrow(scn, start, end, rgba, width=0.015):
    """An arrow from start to end (world coordinates)."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                        np.zeros(3), np.eye(3).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width,
                         np.asarray(start, dtype=float),
                         np.asarray(end, dtype=float))
    scn.ngeom += 1


def overlay(v, texts, figures=()):
    """Set text panels and figures. Call OUTSIDE v.lock(), after v.sync().

    texts:   [(gridpos, labels, values), ...]
    figures: MjvFigures, stacked bottom-up in the right column, each a
             quarter of the window wide and high."""
    if not v.is_running():   # window closed: the call would wait forever
        return
    v.set_texts([(FONT, pos, a, b) for pos, a, b in texts])
    vp = v.viewport
    if figures and vp is not None and vp.width > 0:
        w, h = vp.width // 4, vp.height // 4
        x = vp.left + vp.width - w
        if not v.is_running():   # window closed: the call would wait forever
            return
        v.set_figures([(mujoco.MjrRect(x, vp.bottom + k * h, w, h), f)
                       for k, f in enumerate(figures)])


def pace(frame_start, frame_dt):
    """Sleep so that one frame takes frame_dt seconds of wall time."""
    remaining = frame_dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


def grid_offsets(n, spacing, cols=None):
    """(x, y) offsets of n worlds on a grid, world 0 at the origin."""
    cols = cols or int(np.ceil(np.sqrt(n)))
    return [np.array([(k % cols) * spacing, -(k // cols) * spacing, 0.0])
            for k in range(n)]


def setup_matplotlib(no_window):
    """Return pyplot; with no_window the Agg back end (files only)."""
    import matplotlib
    if no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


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
