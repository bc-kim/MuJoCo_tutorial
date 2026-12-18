"""A small 2D material point method (MPM) in NumPy, for Lecture 8.

Genesis' MPM solver (slides 23-28) is far larger and runs on the GPU, but
every MPM step has the same three parts, and they fit on one page:

  1. P2G   particles -> grid: each particle spreads its mass and momentum,
           plus the force of its stress, onto the 3 x 3 grid nodes around it
  2. Grid  divide momentum by mass to get node velocities, add gravity,
           apply walls and moving rigid bodies (the boundary conditions)
  3. G2P   grid -> particles: each particle reads back its velocity and the
           local velocity gradient C, then moves; its deformation gradient
           F is updated with C in the next P2G

The material lives only in how stress is computed from F (the constitutive
model): elastic (corotated), snow (elastic with plastic yield and hardening)
or water (no shear stiffness, pressure from the volume change J only).

This is the moving least squares MPM (MLS-MPM) of Hu et al., SIGGRAPH 2018,
in the form of Taichi's well-known mpm88/mpm128 examples, written here in
plain NumPy with SI units: a 1 m x 1 m box, g = 9.81 m/s^2, rho = 1000 kg/m^3.

Used by 15_mpm_2d.py and 16_mpm_grid_contact.py.
"""

import numpy as np

ELASTIC, SNOW, WATER = 0, 1, 2
NAMES = {ELASTIC: "elastic", SNOW: "snow", WATER: "water"}


def svd2(F):
    """Closed-form SVD of many 2 x 2 matrices: F = U diag(sig) Vt.

    Polar decomposition first (F = R S, R a rotation), then the eigenvectors
    of the symmetric S. Much faster than np.linalg.svd for this size.
    """
    a, b, c, d = F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1]
    th = np.arctan2(c - b, a + d)
    co, si = np.cos(th), np.sin(th)
    s11 = co * a + si * c                     # S = R^T F (symmetric)
    s12 = co * b + si * d
    s22 = -si * b + co * d
    ph = 0.5 * np.arctan2(2 * s12, s11 - s22)
    cp, sp = np.cos(ph), np.sin(ph)
    sig = np.stack([cp * cp * s11 + 2 * cp * sp * s12 + sp * sp * s22,
                    sp * sp * s11 - 2 * cp * sp * s12 + cp * cp * s22], 1)
    V = np.stack([np.stack([cp, -sp], 1), np.stack([sp, cp], 1)], 1)
    R = np.stack([np.stack([co, -si], 1), np.stack([si, co], 1)], 1)
    return R @ V, sig, V.transpose(0, 2, 1)


class MPM2D:
    def __init__(self, n_grid=64, dt=2e-4, E=2e4, nu=0.2, rho=1000.0,
                 gravity=9.81, wall=3):
        self.n = n_grid
        self.dx = 1.0 / n_grid
        self.inv_dx = float(n_grid)
        self.dt = dt
        self.mu0 = E / (2 * (1 + nu))
        self.la0 = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.rho = rho
        self.p_vol = (0.5 * self.dx) ** 2     # 2 x 2 particles per cell
        self.p_mass = rho * self.p_vol
        self.g = gravity
        self.wall = wall                      # boundary thickness [cells]
        self.x = np.zeros((0, 2))
        self.v = np.zeros((0, 2))
        self.C = np.zeros((0, 2, 2))
        self.F = np.zeros((0, 2, 2))
        self.Jp = np.zeros(0)
        self.mat = np.zeros(0, int)
        self.pad = None                       # optional moving rigid box
        self.time = 0.0

    # ------------------------------------------------------------------ setup
    def add_block(self, lo, hi, material, v0=(0.0, 0.0)):
        """Fill the rectangle lo..hi [m] with particles, 2 per cell per axis."""
        h = 0.5 * self.dx
        xs = np.arange(lo[0] + h / 2, hi[0], h)
        ys = np.arange(lo[1] + h / 2, hi[1], h)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        p = np.stack([X.ravel(), Y.ravel()], 1)
        k = len(p)
        self.x = np.vstack([self.x, p])
        self.v = np.vstack([self.v, np.tile(v0, (k, 1))])
        self.C = np.concatenate([self.C, np.zeros((k, 2, 2))])
        self.F = np.concatenate([self.F, np.tile(np.eye(2), (k, 1, 1))])
        self.Jp = np.concatenate([self.Jp, np.ones(k)])
        self.mat = np.concatenate([self.mat, np.full(k, material)])
        return slice(len(self.x) - k, len(self.x))

    def set_pad(self, lo, hi, velocity=(0.0, 0.0)):
        """A rigid box moved by a script (kinematic), coupled through the grid."""
        self.pad = {"lo": np.array(lo, float), "hi": np.array(hi, float),
                    "v": np.array(velocity, float)}

    # ------------------------------------------------------- constitutive law
    def stress(self):
        """Kirchhoff stress of every particle; updates F and Jp for plasticity."""
        F = self.F
        U, sig, Vt = svd2(F)
        snow = self.mat == SNOW
        water = self.mat == WATER
        # Hardening: snow gets stiffer as it is compressed (Jp < 1).
        h = np.where(snow, np.exp(10 * (1 - self.Jp)), 1.0)
        mu = np.where(water, 0.0, self.mu0 * h)
        la = self.la0 * h
        if snow.any():                               # plastic yield
            s_new = np.clip(sig[snow], 1 - 2.5e-2, 1 + 4.5e-3)
            self.Jp[snow] *= sig[snow].prod(1) / s_new.prod(1)
            sig[snow] = s_new
        J = sig.prod(1)
        # Water keeps only its volume change; snow keeps the clipped F.
        F = np.where(water[:, None, None], np.sqrt(J)[:, None, None] * np.eye(2), F)
        F_snow = U @ (sig[:, :, None] * Vt)
        F = np.where(snow[:, None, None], F_snow, F)
        self.F = F
        R = U @ Vt                                   # rotation part of F
        tau = (2 * mu[:, None, None] * (F - R) @ F.transpose(0, 2, 1)
               + (la * J * (J - 1))[:, None, None] * np.eye(2))
        return tau

    # ------------------------------------------------------------------- step
    def step(self):
        n, dx, inv_dx, dt = self.n, self.dx, self.inv_dx, self.dt
        x, v, C = self.x, self.v, self.C
        N = len(x)

        # 1. P2G -----------------------------------------------------------
        self.F = (np.eye(2) + dt * C) @ self.F
        base = (x * inv_dx - 0.5).astype(int)        # lower-left node of 3 x 3
        fx = x * inv_dx - base
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        tau = self.stress()
        affine = -dt * self.p_vol * 4 * inv_dx ** 2 * tau + self.p_mass * C
        idx, wt, dpos = [], [], []
        for i in range(3):
            for j in range(3):
                off = np.array([i, j])
                idx.append((base[:, 0] + i) * n + base[:, 1] + j)
                wt.append(w[i][:, 0] * w[j][:, 1])
                dpos.append((off - fx) * dx)
        idx = np.concatenate(idx)
        wt = np.concatenate(wt)
        dpos = np.concatenate(dpos)
        rep = np.tile(np.arange(N), 9)
        mom = wt[:, None] * (self.p_mass * v[rep]
                             + np.einsum("kab,kb->ka", affine[rep], dpos))
        gm = np.bincount(idx, wt * self.p_mass, minlength=n * n)
        gvx = np.bincount(idx, mom[:, 0], minlength=n * n)
        gvy = np.bincount(idx, mom[:, 1], minlength=n * n)

        # 2. Grid ----------------------------------------------------------
        has = gm > 0
        gv = np.zeros((n * n, 2))
        gv[has, 0] = gvx[has] / gm[has]
        gv[has, 1] = gvy[has] / gm[has] - dt * self.g
        gi, gj = np.divmod(np.arange(n * n), n)
        b = self.wall
        side = (gi < b) | (gi >= n - b)              # side walls: sticky
        gv[side] = 0
        gv[(gj < b) & (gv[:, 1] < 0), 1] = 0         # floor and ceiling:
        gv[(gj >= n - b) & (gv[:, 1] > 0), 1] = 0    # no flow through
        self.pad_force = np.zeros(2)
        if self.pad is not None:                     # rigid box: nodes inside
            p = self.pad                             # move with it (no slip)
            node = np.stack([gi, gj], 1) * dx
            inside = has & (node >= p["lo"]).all(1) & (node <= p["hi"]).all(1)
            # Force on the pad = momentum the pad removes from the grid / dt.
            dmom = gm[inside, None] * (gv[inside] - p["v"])
            self.pad_force = dmom.sum(0) / dt
            gv[inside] = p["v"]
            p["lo"] = p["lo"] + dt * p["v"]
            p["hi"] = p["hi"] + dt * p["v"]

        # 3. G2P -----------------------------------------------------------
        g = gv[idx]
        new_v = np.zeros((N, 2))
        new_v[:, 0] = np.bincount(rep, wt * g[:, 0], minlength=N)
        new_v[:, 1] = np.bincount(rep, wt * g[:, 1], minlength=N)
        outer = (4 * inv_dx ** 2) * wt[:, None, None] * g[:, :, None] * dpos[:, None, :]
        new_C = np.zeros((N, 4))
        flat = outer.reshape(-1, 4)
        for k in range(4):
            new_C[:, k] = np.bincount(rep, flat[:, k], minlength=N)
        self.v = new_v
        self.C = new_C.reshape(N, 2, 2)
        self.x = x + dt * new_v
        self.time += dt

    def run(self, t, every=None, callback=None):
        """Advance t seconds; call callback(self) every `every` seconds."""
        steps = int(round(t / self.dt))
        k = int(round(every / self.dt)) if every else 0
        for s in range(steps):
            self.step()
            if k and (s + 1) % k == 0 and callback:
                callback(self)
