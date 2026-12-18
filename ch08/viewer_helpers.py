"""Small helpers shared by the Lecture 8 MuJoCo viewers (scripts 01-05).

Each script steps the physics itself and draws live text panels and plots
on top of the passive viewer. The pieces they all need are here:

  Keys            Space = pause / resume, Right arrow = one frame while
                  paused, Backspace = start again
  make_figure     a live MjvFigure (title, axes, named coloured lines)
  add_point       append one (x, y) point to a figure line
  right_column    rectangles for figures stacked at the bottom right
  key_help        the key-help panel text
  sleep_until     real-time (or slow-motion) pacing

Two rules learned the hard way:
  * v.set_texts(...) and v.set_figures(...) wait for the render thread,
    which needs the viewer lock. Call them OUTSIDE `with v.lock():`
    (after v.sync()), or the window freezes.
  * Figure rectangles must include the viewport origin (vp.left, vp.bottom).
"""

import threading
import time

import mujoco

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos

# Line colours used in all the figures (red, blue, green, gold, purple, grey).
COLORS = [(0.9, 0.3, 0.2), (0.25, 0.55, 1.0), (0.3, 0.8, 0.35),
          (1.0, 0.75, 0.15), (0.75, 0.4, 0.9), (0.7, 0.7, 0.7)]


class Keys:
    """key_callback for launch_passive. The script reads the flags."""

    def __init__(self):
        self.paused = False
        self.single = 0          # frames to advance while paused
        self.reset = True        # True once at start: the first loop resets

    def __call__(self, keycode):
        if keycode == KEY_SPACE:
            self.paused = not self.paused
        elif keycode == KEY_RIGHT and self.paused:
            self.single += 1
        elif keycode == KEY_BACKSPACE:
            self.reset = True

    def frames_to_run(self):
        """How many frames of physics to run in this loop iteration."""
        if not self.paused:
            return 1
        n, self.single = self.single, 0
        return n

    def status(self, finished=False, speed=1.0):
        if finished:
            return "finished: Backspace to replay"
        if self.paused:
            return "PAUSED"
        return "running" if speed == 1 else f"running at {speed:g}x"


def key_help(status, right_arrow="one frame (when paused)",
             backspace="start again", close="close: next window"):
    """(labels, values) for the key-help panel."""
    labels = "\n".join(["Space", "Right arrow", "Backspace", "Close window"])
    values = "\n".join([f"pause / resume  [{status}]", right_arrow,
                        backspace, close])
    return labels, values


def make_figure(title, xlabel, xrange, yrange, lines, extend=False,
                xformat="%.1f", yformat="%.1f", grid=(4, 4)):
    """An MjvFigure with fixed axes (extend=True lets them grow).

    lines: list of (name, rgb) for the legend.
    """
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.gridsize[:] = grid
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = int(extend)
    fig.flg_legend = 1
    fig.figurergba[3] = 0.6           # semi-transparent background
    fig.xformat = xformat             # default "%.0f" rounds the ticks
    fig.yformat = yformat
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb
    return fig


def clear(*figs):
    for fig in figs:
        fig.linepnt[:] = 0


def add_point(fig, line, x, y):
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[line, 2 * n] = x
        fig.linedata[line, 2 * n + 1] = y
        fig.linepnt[line] = n + 1


def right_column(vp, figs, frac=4):
    """[(MjrRect, fig), ...] stacked from the bottom-right corner up.

    Each figure is 1/frac of the window wide and high.
    """
    w, h = vp.width // frac, vp.height // frac
    x = vp.left + vp.width - w
    return [(mujoco.MjrRect(x, vp.bottom + i * h, w, h), fig)
            for i, fig in enumerate(figs)]


def sleep_until(frame_start, frame_sim_time, speed):
    """Sleep so that frame_sim_time of simulation takes frame_sim_time/speed."""
    remaining = frame_sim_time / speed - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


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
