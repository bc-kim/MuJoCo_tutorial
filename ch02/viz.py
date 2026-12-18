"""Lecture 2: small helpers for the viewer windows of the example scripts.

The scripts print their results to the terminal and then open a MuJoCo
viewer that shows the same idea: text panels, live plots (MjvFigure) and,
often, several models drawn side by side in one scene through user_scn.
These helpers hold the code that would otherwise repeat in every script.
They follow the Lecture 1 examples (ch01/02, 03, 05).

Keys handled by Keys (the scripts step the physics themselves):
  Space        pause / resume
  Right arrow  one step while paused
  Backspace    reset

Two rules that are easy to get wrong:
  * v.set_texts and v.set_figures wait for the render thread, which needs
    the viewer lock. Call them AFTER v.sync(), never inside `with v.lock()`,
    or the window freezes (deadlock). show_overlays() does this for you.
  * Figure rectangles are in window pixels: add the viewport origin
    (vp.left, vp.bottom), which moves when a side UI panel is open.
"""

import threading
import time

import mujoco
import numpy as np

KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259
FONT = mujoco.mjtFontScale.mjFONTSCALE_150
GRID = mujoco.mjtGridPos


class Keys:
    """key_callback for launch_passive: Space, Right arrow, Backspace."""

    def __init__(self, step_key: bool = True):
        self.paused = False
        self.single = 0          # pending single steps (Right arrow)
        self.reset = False
        self.step_key = step_key

    def __call__(self, keycode: int):
        if keycode == KEY_SPACE:
            self.paused = not self.paused
        elif keycode == KEY_RIGHT and self.paused and self.step_key:
            self.single += 1
        elif keycode == KEY_BACKSPACE:
            self.reset = True

    def take_reset(self) -> bool:
        """True once after Backspace was pressed."""
        if self.reset:
            self.reset = False
            return True
        return False

    def ticks(self, per_frame: int) -> int:
        """How many physics ticks to run this frame."""
        n = 0 if self.paused else per_frame
        n += self.single
        self.single = 0
        return n

    def status(self, speed: float = 1.0) -> str:
        if self.paused:
            return "PAUSED"
        return "running" if speed == 1 else f"running {speed:g}x"


def help_panel(keys: Keys, speed: float = 1.0, step_text="one step",
               reset_text="reset", extra=()):
    """Bottom-left key help. extra: (label, value) rows shown first."""
    labels = [a for a, _ in extra]
    values = [b for _, b in extra]
    if extra:
        labels.append("")
        values.append("")
    labels += ["Space", "Backspace", "Close window"]
    values += [keys.status(speed), reset_text, "continue the script"]
    if keys.step_key:
        labels.insert(len(labels) - 2, "Right arrow")
        values.insert(len(values) - 2, f"{step_text} (when paused)")
    return "\n".join(labels), "\n".join(values)


# --------------------------------------------------------------------------
# Live plots
# --------------------------------------------------------------------------
def make_figure(title, xrange, yrange, lines=(), xlabel="time [s]",
                xformat="%.1f", yformat="%.1f", extend=False, grid=(4, 4),
                legend=None):
    """An MjvFigure with fixed axes. lines: (name, rgb) per line.
    The legend is off by default for more than two lines (it would cover
    the plot); the text panels name the colours instead.
    MuJoCo may widen the y range to get round tick values (0..1.05 is drawn
    as 0..2, -7..3 as -10..10). Ranges whose tick step span/(grid - 1) is a
    round number (1, 2, 3, 5, 10 ...) are kept as given."""
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = xlabel
    fig.gridsize[:] = grid
    fig.range[0] = xrange
    fig.range[1] = yrange
    fig.flg_extend = int(extend)
    if legend is None:
        legend = 1 < len(lines) <= 2
    fig.flg_legend = int(legend)
    fig.figurergba[3] = 0.6              # semi-transparent background
    fig.xformat = xformat                # default "%.0f" rounds the ticks
    fig.yformat = yformat
    for i, (name, rgb) in enumerate(lines):
        fig.linename[i] = name
        fig.linergb[i] = rgb[:3]
    return fig


def add_point(fig, line, x, y):
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[line, 2 * n] = x
        fig.linedata[line, 2 * n + 1] = y
        fig.linepnt[line] = n + 1


def clear(*figs):
    for fig in figs:
        fig.linepnt[:] = 0


def show_overlays(v, texts, figures=(), fig_w=4, fig_h=3):
    """Set the text panels and stack the figures in the right column,
    from the bottom up, each 1/fig_w of the width and 1/fig_h of the height.
    Call after v.sync(), outside v.lock()."""
    if not v.is_running():   # window closed: the call would wait forever
        return
    v.set_texts(list(texts))
    vp = v.viewport
    if figures and vp is not None and vp.width > 0:
        w, h = vp.width // fig_w, vp.height // fig_h
        x = vp.left + vp.width - w
        if not v.is_running():   # window closed: the call would wait forever
            return
        v.set_figures([(mujoco.MjrRect(x, vp.bottom + i * h, w, h), f)
                       for i, f in enumerate(figures)])


# --------------------------------------------------------------------------
# Several models in one scene
# --------------------------------------------------------------------------
def add_world(scn, m, d, opt, pert, offset=None, rgb=None, alpha=None,
              cat=mujoco.mjtCatBit.mjCAT_DYNAMIC):
    """Draw the geoms of (m, d) into scn, shifted by offset, recoloured."""
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, cat, scn)
    for g in range(start, scn.ngeom):
        geom = scn.geoms[g]
        if offset is not None:
            geom.pos[:] = geom.pos + np.asarray(offset)
        if rgb is not None:
            geom.rgba[:3] = rgb
        if alpha is not None:
            geom.rgba[3] = alpha
    return range(start, scn.ngeom)


def add_geom(scn, gtype, size, pos, rgba, mat=None, label=""):
    """One custom geom (marker, ghost, label) in user_scn."""
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=float),
                        np.asarray(pos, dtype=float),
                        np.eye(3).flatten() if mat is None
                        else np.asarray(mat, dtype=float).flatten(),
                        np.asarray(rgba, dtype=np.float32))
    if label:
        g.label = label
    scn.ngeom += 1
    return g


def add_label(scn, pos, text, rgba=(1, 1, 1, 1)):
    """Text floating at a 3D position."""
    return add_geom(scn, mujoco.mjtGeom.mjGEOM_LABEL, [0.05, 0.05, 0.05],
                    pos, rgba, label=text)


def add_line(scn, p0, p1, rgba, width=3.0):
    """A line segment from p0 to p1 (a connector geom)."""
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], p0, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width,
                             np.asarray(p0, float), np.asarray(p1, float))
    return g


def pace(frame_start: float, frame_dt: float):
    """Sleep for the rest of the frame (real-time playback)."""
    remaining = frame_dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


# ==========================================================================
# Videos for the slides (no window needed: run with MUJOCO_GL=egl on servers)
# ==========================================================================
def studio(spec: mujoco.MjSpec):
    """A light gradient sky and a 1280 x 720 offscreen buffer for videos."""
    spec.add_texture(name="video_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]   # brighter than the default 0.1 / 0.4
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]


def project(scn, p, width, height):
    """Pixel position (u, v) of the 3D point p in the last rendered scene."""
    c0, c1 = scn.camera[0], scn.camera[1]                # left and right eye
    pos = (np.asarray(c0.pos) + np.asarray(c1.pos)) / 2
    fwd, up = np.asarray(c0.forward), np.asarray(c0.up)
    right = np.cross(fwd, up)
    v = np.asarray(p, float) - pos
    z = v @ fwd
    x, y = (v @ right) * c0.frustum_near / z, (v @ up) * c0.frustum_near / z
    half_h = (c0.frustum_top - c0.frustum_bottom) / 2
    half_w = c0.frustum_width or half_h * width / height  # 0 means: from the aspect ratio
    u = (x - c0.frustum_center + half_w) / (2 * half_w) * width
    vv = (c0.frustum_top - y) / (2 * half_h) * height
    return u, vv


def font(size, bold=False):
    """DejaVu Sans from matplotlib, so no system fonts are needed."""
    import matplotlib
    from pathlib import Path
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def record(m, d, advance, seconds, cam, path, decorate=None, overlay=None, opt=None,
           fps=30, size=(1280, 720), hold=1.0):
    """Render a video: advance(t) steps the simulation to time t, decorate(scn)
    adds markers, overlay(draw, scn) writes text with PIL. Saves an MP4."""
    import mediapy
    from PIL import Image, ImageDraw
    frames = []
    with mujoco.Renderer(m, size[1], size[0]) as r:
        for k in range(int(round(seconds * fps)) + 1):
            advance(k / fps)
            if opt is None:
                r.update_scene(d, cam)
            else:
                r.update_scene(d, cam, scene_option=opt)
            if decorate is not None:
                decorate(r.scene)
            img = Image.fromarray(r.render())
            if overlay is not None:
                overlay(ImageDraw.Draw(img), r.scene)
            frames.append(np.asarray(img))
    frames += [frames[-1]] * int(hold * fps)
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(path, frames, fps=fps)
    print(f"Saved {path} ({len(frames)} frames at {fps} Hz)")


def text(draw, xy, s, fnt, fill=(30, 30, 30), anchor="la", box=True):
    """Text with a white box behind it, so it stays readable over the scene."""
    if box:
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
