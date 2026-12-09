"""Shape prior: one common outer shape learned from a set of 3D specimens, and the map of each specimen onto it.

For specimens whose outer shape is the same in reality (e.g. embryos inside a rigid egg shell), so that differences
between their reconstructions are technical (section compression, stacking shear, missing end sections). Every
specimen's outer surface is fitted as a smooth star-shaped surface around its own centre line (`ShellFit`); the
prior is the median of all fitted surfaces (and, optionally, their mirror images); each specimen is then mapped onto
the prior by a radial map that keeps the relative depth below the surface, so the internal layering is preserved.
See docs/development/3D_reconstruction.md, section "Shape prior".
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class ShapePriorWarning(UserWarning):
    """The learned shape prior is not stable, or some specimens do not fit it."""


def fibonacci_sphere(n: int) -> np.ndarray:
    """n nearly uniformly spread unit vectors (n, 3)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(phi), np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th)]


def _kernel_interp(u, directions, values, sigma_deg: float, chunk: int = 50_000) -> np.ndarray:
    """Gaussian-kernel (on the sphere) interpolation of per-direction values (n_dir, k) at unit vectors u (n, 3).
    The exponent is shifted by its row maximum, so the nearest direction always has weight 1 (no underflow)."""
    s2 = np.radians(sigma_deg) ** 2
    D = np.asarray(directions, np.float32)
    V = np.asarray(values, np.float64)
    out = np.empty((len(u), V.shape[1]), np.float64)
    for i in range(0, len(u), chunk):
        C = np.asarray(u[i:i + chunk], np.float32) @ D.T
        K = np.exp((C - C.max(1, keepdims=True)) / s2).astype(np.float64)
        out[i:i + chunk] = (K @ V) / K.sum(1, keepdims=True)
    return out


def _cap_quantiles(r, u, directions, cap_deg, quantile, min_points, chunk=50_000):
    """Per direction: number of points within cap_deg and the `quantile` of their r (nan below min_points).
    Memory stays O(points x directions in the cap) (the incidence is built chunk by chunk as index pairs)."""
    cosc = np.cos(np.radians(cap_deg))
    D = np.asarray(directions, np.float32)
    pi, di = [], []
    for i in range(0, len(u), chunk):
        a, b = np.nonzero(np.asarray(u[i:i + chunk], np.float32) @ D.T > cosc)
        pi.append(a + i), di.append(b)
    pi, di = np.concatenate(pi), np.concatenate(di)
    order = np.argsort(di, kind="stable")
    pi, di = pi[order], di[order]
    bounds = np.searchsorted(di, np.arange(len(D) + 1))
    counts = np.diff(bounds)
    q = np.full(len(D), np.nan)
    for k in np.flatnonzero(counts >= min_points):
        q[k] = np.percentile(r[pi[bounds[k]:bounds[k + 1]]], quantile)
    return counts, q


def _check_points(points, name="points") -> np.ndarray:
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"{name} must be an (n, 3) array, got shape {P.shape}")
    return P


def _sphere_smooth(directions, values, sigma_deg: float, weights=None) -> np.ndarray:
    """Weighted Gaussian smoothing of per-direction values (n_dir, k) on the sphere; zero weight = filled in."""
    D = np.asarray(directions, float)
    G = np.exp((D @ D.T - 1) / np.radians(sigma_deg) ** 2)
    V = np.atleast_2d(np.asarray(values, float).T).T
    w = np.ones(len(D)) if weights is None else np.asarray(weights, float)
    return (G @ (w[:, None] * np.nan_to_num(V))) / np.maximum(G @ w, 1e-12)[:, None]


def _slab_profile(x, v, edges, lo=2.0, hi=98.0, sigma_slabs=1.5, min_points=40):
    """Centre of v per slab along x (smoothed over slabs) and one half-extent (the median of the middle slabs: the
    ends of a rounded body are narrower by shape, not by artefact)."""
    from scipy.ndimage import gaussian_filter1d
    mids = 0.5 * (edges[1:] + edges[:-1])
    cen, half = np.full(len(mids), np.nan), np.full(len(mids), np.nan)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= a) & (x < b)
        if m.sum() >= min_points:
            q0, q1 = np.percentile(v[m], [lo, hi])
            cen[k], half[k] = 0.5 * (q0 + q1), 0.5 * (q1 - q0)
    ok = np.isfinite(cen)
    if ok.sum() < 2:
        raise ValueError("too few points along the long axis to fit a surface")
    cen = gaussian_filter1d(np.interp(mids, mids[ok], cen[ok]), sigma_slabs, mode="nearest")
    half = np.interp(mids, mids[ok], half[ok])
    middle = np.abs(mids - np.median(x)) < 0.25 * (edges[-1] - edges[0])
    return mids, cen, float(np.median(half[middle] if middle.any() else half))


def _cylinder_fit(sp, quantile, n_x=20, n_theta=72, sigma_x=1.0, sigma_theta=1.2, min_points=8):
    """Finer pass on the unit-ball coordinates: per slab along the long axis x angle about it (5 deg), the
    `quantile` of the cross-section radius relative to the unit sphere's radius there, smoothed (circular in angle).
    Returns the ratio grid (n_x, n_theta) and the slab edges."""
    from scipy.ndimage import gaussian_filter
    x = np.clip(sp[:, 0], -0.999, 0.999)
    rel = np.hypot(sp[:, 1], sp[:, 2]) / np.sqrt(1 - x ** 2)
    th = np.arctan2(sp[:, 2], sp[:, 1])
    edges = np.linspace(-0.9, 0.9, n_x + 1)
    ix = np.clip(np.digitize(x, edges) - 1, 0, n_x - 1)
    it = ((th + np.pi) / (2 * np.pi) * n_theta).astype(int) % n_theta
    ratio, cnt = np.full((n_x, n_theta), np.nan), np.zeros((n_x, n_theta))
    cell = ix * n_theta + it
    order = np.argsort(cell, kind="stable")
    bounds = np.searchsorted(cell[order], np.arange(n_x * n_theta + 1))
    for k in range(n_x * n_theta):
        sel = order[bounds[k]:bounds[k + 1]]
        cnt.flat[k] = len(sel)
        if len(sel) >= min_points:
            ratio.flat[k] = np.percentile(rel[sel], quantile)
    w = np.where(np.isfinite(ratio), np.sqrt(cnt), 0.0)
    num = gaussian_filter(np.nan_to_num(ratio) * w, (sigma_x, sigma_theta), mode=("nearest", "wrap"))
    den = gaussian_filter(w, (sigma_x, sigma_theta), mode=("nearest", "wrap"))
    return np.where(den > 1e-6, num / np.maximum(den, 1e-9), 1.0), edges


def _cylinder_apply(sp, grid, edges):
    """Divide the cross-section radius by the bilinearly interpolated ratio grid (faded out towards the poles,
    where the cross-section is ill-defined)."""
    n_x, n_theta = grid.shape
    x = np.clip(sp[:, 0], -0.999, 0.999)
    th = np.arctan2(sp[:, 2], sp[:, 1])
    xc = 0.5 * (edges[1:] + edges[:-1])
    fx = np.clip(np.interp(x, xc, np.arange(n_x)), 0, n_x - 1)
    x0 = np.floor(fx).astype(int)
    x1, ux = np.minimum(x0 + 1, n_x - 1), fx - x0
    ft = (th + np.pi) / (2 * np.pi) * n_theta - 0.5
    t0 = np.floor(ft).astype(int)
    ut = ft - t0
    t0 %= n_theta
    t1 = (t0 + 1) % n_theta
    R = ((1 - ux) * ((1 - ut) * grid[x0, t0] + ut * grid[x0, t1])
         + ux * ((1 - ut) * grid[x1, t0] + ut * grid[x1, t1]))
    R = 1 + np.clip((0.95 - np.abs(x)) / 0.2, 0, 1) * (R - 1)
    out = sp.copy()
    out[:, 1:] /= R[:, None]
    return out


@dataclass
class ShellFit:
    """Outer surface of one specimen, in the prior frame (axis 0 = long axis).

    to_ball maps points into unit-ball coordinates (the surface becomes the unit sphere, depth below it is kept
    relative): scaled coordinates s = ((x - cx) / a, (y - cy(x)) / b, (z - cz(x)) / c) around the centre line,
    divided by the surface radius along their direction (and, with `cylinder`, by a finer per-slab x angle radius).
    """
    center: float
    half_axes: np.ndarray
    slab_mids: np.ndarray
    center_line: np.ndarray            # (n_slabs, 2): centre of axes 1 and 2 per slab
    directions: np.ndarray
    radius: np.ndarray                 # smoothed surface radius per direction (scaled coordinates)
    radius_raw: np.ndarray             # before smoothing (nan where a direction had too few points)
    counts: np.ndarray
    cylinder: np.ndarray | None
    cylinder_edges: np.ndarray | None
    settings: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, points, n_directions: int = 600, cap_deg: float = 14.0, smooth_deg: float = 22.0,
            quantile: float = 97.0, n_slabs: int = 24, cylinder: bool = True, min_points_direction: int = 15,
            max_points: int = 200_000, seed: int = 0) -> "ShellFit":
        """Fit the surface of one specimen (points (n, 3) in the prior frame, axis 0 = long axis).

        Long axis: centre and half-length from the 1-99 % quantiles. Axes 1 and 2: centre line per slab (`n_slabs`,
        2-98 % quantiles, smoothed) and one half-extent each. Surface radius: the `quantile` of the scaled radius
        among the points within `cap_deg` of each of `n_directions` directions, smoothed on the sphere over
        `smooth_deg` (weighted by point counts, so directions with too few points are filled from their
        neighbourhood)."""
        P = _check_points(points)
        P = P[np.isfinite(P).all(1)]
        if not (0 < quantile <= 100 and 0 < cap_deg < 90 and n_directions >= 20 and n_slabs >= 4):
            raise ValueError("need 0 < quantile <= 100, 0 < cap_deg < 90, n_directions >= 20, n_slabs >= 4")
        if len(P) > max_points:
            P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
        if len(P) < 200:
            raise ValueError(f"too few finite points to fit a surface ({len(P)}, need >= 200)")
        x = P[:, 0]
        q0, q1 = np.percentile(x, [1, 99])
        cx, a = 0.5 * (q0 + q1), 0.5 * (q1 - q0) / 0.97          # 1-99 % covers ~0.97 of the half-length
        edges = np.linspace(cx - a, cx + a, n_slabs + 1)
        mids, cy, b = _slab_profile(x, P[:, 1], edges)
        _, cz, c = _slab_profile(x, P[:, 2], edges)
        D = fibonacci_sphere(n_directions)
        f = cls(cx, np.array([a, b, c]), mids, np.c_[cy, cz], D, np.ones(n_directions), np.ones(n_directions),
                np.zeros(n_directions), None, None,
                dict(n_directions=n_directions, cap_deg=cap_deg, smooth_deg=smooth_deg, quantile=quantile,
                     n_slabs=n_slabs, cylinder=cylinder, min_points_direction=min_points_direction))
        s = f._scaled(P)
        r = np.linalg.norm(s, axis=1)
        u = s / np.maximum(r, 1e-12)[:, None]
        nd, Rd = _cap_quantiles(r, u, D, cap_deg, quantile, min_points_direction)
        if np.isfinite(Rd).sum() < 0.2 * n_directions:
            raise ValueError("fewer than 20 % of the directions have enough points: too few points for "
                             f"n_directions={n_directions} / cap_deg={cap_deg}")
        w = np.where(np.isfinite(Rd), np.sqrt(nd), 0.0)
        f.radius, f.radius_raw, f.counts = _sphere_smooth(D, Rd, smooth_deg, w)[:, 0], Rd, nd
        if cylinder:
            sp = s / _kernel_interp(u, D, f.radius[:, None], smooth_deg / 2)
            f.cylinder, f.cylinder_edges = _cylinder_fit(sp, quantile)
        return f

    def _scaled(self, P):
        x = P[:, 0]
        cy = np.interp(x, self.slab_mids, self.center_line[:, 0])
        cz = np.interp(x, self.slab_mids, self.center_line[:, 1])
        a, b, c = self.half_axes
        return np.c_[(x - self.center) / a, (P[:, 1] - cy) / b, (P[:, 2] - cz) / c]

    def to_ball(self, points) -> np.ndarray:
        """Unit-ball coordinates of points (n, 3, prior frame): the fitted surface is the unit sphere."""
        s = self._scaled(_check_points(points))
        r = np.linalg.norm(s, axis=1)
        u = s / np.maximum(r, 1e-12)[:, None]
        sp = s / _kernel_interp(u, self.directions, self.radius[:, None], self.settings["smooth_deg"] / 2)
        if self.cylinder is not None:
            sp = _cylinder_apply(sp, self.cylinder, self.cylinder_edges)
        return sp

    def surface(self) -> np.ndarray:
        """Physical surface points along every direction (n_dir, 3), around the specimen's own centre line."""
        return self.radius[:, None] * self.directions * self.half_axes

    @property
    def hole_fraction(self) -> float:
        """Fraction of directions without enough points (their radius was filled from the neighbourhood)."""
        return float(np.mean(~np.isfinite(self.radius_raw)))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _principal_frame(arrays) -> np.ndarray:
    """Common principal axes (rows, longest first, right-handed) of specimens, each centred on its own mean."""
    X = np.concatenate([a - a.mean(0) for a in arrays])
    w, V = np.linalg.eigh(np.cov(X.T))
    F = V[:, np.argsort(w)[::-1]].T
    F *= np.sign(F[np.arange(3), np.argmax(np.abs(F), 1)])[:, None]
    if np.linalg.det(F) < 0:
        F[2] *= -1
    return F


def _mirror_index(directions, axis: int) -> np.ndarray:
    m = np.ones(3)
    m[axis] = -1
    return np.argmax((directions * m) @ directions.T, 1)


def _template(surfaces, directions, mirror_axis, sigma_deg):
    """Median of the surfaces (k, n_dir, 3) and their mirror images, smoothed on the sphere."""
    S = surfaces
    if mirror_axis is not None:
        m = np.ones(3)
        m[mirror_axis] = -1
        S = np.concatenate([S, S[:, _mirror_index(directions, mirror_axis)] * m])
    return _sphere_smooth(directions, np.median(S, 0), sigma_deg)


@dataclass
class ShapePrior:
    """A shape prior learned with `learn_shape_prior`.

    template: surface points (n_dir, 3, input units) along `directions`, in the prior frame; frame: rows = the prior
    axes in input coordinates (axis 0 = long axis); fits: {specimen: ShellFit}; table: per specimen size relative to the
    template (`scale`), per-axis stretch (`stretch_0..2`), remaining shape difference (`deviation`), fraction of
    directions without points (`holes`), `fits_prior` and the `problem`; stability: bootstrap / leave-one-out
    summary and the verdict."""
    template: np.ndarray
    directions: np.ndarray
    frame: np.ndarray
    fits: dict
    table: pd.DataFrame
    stability: dict
    settings: dict
    surfaces: np.ndarray | None = None
    bootstrap: np.ndarray | None = None
    figure: object = None

    def to_frame(self, points) -> np.ndarray:
        return np.asarray(points, float) @ self.frame.T

    def from_frame(self, q) -> np.ndarray:
        return np.asarray(q, float) @ self.frame

    def fit_specimen(self, points, name: str = "specimen", check: bool = True) -> ShellFit:
        """The surface of a specimen that was not used to learn the prior (points in input coordinates); with
        `check`, a ShapePriorWarning when it does not have the prior's shape (see `check_fit`)."""
        fit = ShellFit.fit(self.to_frame(points), **self.settings["fit"])
        if check:
            self.check_fit(fit, name)
        return fit

    def check_fit(self, fit: ShellFit, name: str = "specimen", warn: bool = True) -> dict:
        """Size and shape deviation of a fitted surface against the prior; warns (ShapePriorWarning) when the
        deviation exceeds settings['shape_tol'] or too many directions were filled in (settings['max_holes'])."""
        r = _shape_fit(fit.surface(), self.template)
        r["holes"] = fit.hole_fraction
        r.update(_verdict(r, self.settings))
        if warn and r["problem"]:
            warnings.warn(f"{name} does not fit the shape prior: {r['problem']}", ShapePriorWarning, stacklevel=3)
        return r

    def map(self, points, name=None, fit: ShellFit | None = None, fit_points=None,
            return_depth: bool = False):
        """Map points of one specimen onto the prior shape (input coordinates in, input axes out, centred on the
        prior's centre). The specimen's surface is `fit`, else fits[name], else fitted on `fit_points` (e.g. its
        cells, when mapping its RNA molecules), else on the points themselves. return_depth: also the relative
        radius (1 = on the surface, < 1 inside)."""
        if fit is None:
            if name is not None and name in self.fits:
                fit = self.fits[name]
            else:
                fit = self.fit_specimen(points if fit_points is None else fit_points,
                                        name="specimen" if name is None else str(name))
        sp = fit.to_ball(self.to_frame(points))
        r = np.linalg.norm(sp, axis=1)
        u = sp / np.maximum(r, 1e-12)[:, None]
        out = self.from_frame(r[:, None] * _kernel_interp(u, self.directions, self.template,
                                                         self.settings["interp_deg"]))
        return (out, r) if return_depth else out

    def map_all(self, specimens: dict) -> dict:
        """{name: mapped points} for {name: points} of the specimens the prior was learned from."""
        return {n: self.map(P, name=n) for n, P in specimens.items()}

    @property
    def extent(self) -> np.ndarray:
        """Template size along the prior axes (input units)."""
        return self.template.max(0) - self.template.min(0)

    # ------------------------------------------------------------------ plot
    def plot(self, path=None, show: bool | None = None, n_bootstrap_lines: int = 30):
        """Outlines of the prior (black), of the specimens (grey) and of bootstrap priors (blue) in the three
        planes of the prior frame, and the per-specimen shape deviation and size. Saved to `path` when given."""
        import matplotlib.pyplot as plt
        names = self.settings["axis_names"]
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.9), gridspec_kw={"width_ratios": [1.6, 1.6, 1, 1.4]})
        th = np.linspace(0, 2 * np.pi, 361)
        sig = self.settings["interp_deg"]
        boots = [] if self.bootstrap is None else list(self.bootstrap[:n_bootstrap_lines])
        surf = [] if self.surfaces is None else list(self.surfaces)
        for j, (a, b) in enumerate(((0, 1), (0, 2), (2, 1))):
            u = np.zeros((len(th), 3))
            u[:, a], u[:, b] = np.cos(th), np.sin(th)
            for S, col, lw in ([(S, "#bbbbbb", 0.6) for S in surf] + [(S, "#6baed6", 0.5) for S in boots]
                               + [(self.template, "k", 2.0)]):
                q = _kernel_interp(u, self.directions, S, sig)
                ax[j].plot(q[:, a], q[:, b], color=col, lw=lw)
            ax[j].set_aspect("equal")
            u_ = f" ({self.settings.get('unit')})" if self.settings.get("unit") else ""
            ax[j].set_xlabel(f"{names[a]}{u_}", fontsize=8), ax[j].set_ylabel(f"{names[b]}{u_}", fontsize=8)
            ax[j].tick_params(labelsize=7)
        ax[0].set_title("black: prior, grey: specimens, blue: bootstrap priors", fontsize=9)
        ext = self.extent
        ax[1].set_title(f"prior {ext[0]:.4g} x {ext[1]:.4g} x {ext[2]:.4g} {self.settings.get('unit', '')}",
                        fontsize=9)
        T = self.table
        tol = self.settings["shape_tol"]
        x = np.arange(len(T))
        ax[3].bar(x, 100 * T["deviation"], color=np.where(T["fits_prior"], "#555555", "#d62728"))
        ax[3].axhline(100 * tol, color="#d62728", lw=0.8, ls="--")
        ax[3].set_xticks(x)
        ax[3].set_xticklabels(T.index.astype(str), rotation=90, fontsize=6)
        ax[3].set_ylabel("shape deviation (%)", fontsize=8)
        a2 = ax[3].twinx()
        a2.plot(x, T["scale"], "o", mfc="none", color="#1f77b4", ms=4)
        a2.set_ylabel("size / prior", color="#1f77b4", fontsize=8)
        a2.tick_params(labelsize=7)
        st = self.stability
        verdict = "stable" if st["stable"] else "NOT STABLE: " + "; ".join(st["reasons"])
        nfit = int(T["fits_prior"].sum()) if "fits_prior" in T else len(T)
        ok = st["stable"] and st.get("shared_shape", True)
        ax[3].set_title(f"{nfit} / {len(T)} specimens fit the prior (red: do not)\nbootstrap spread p95 "
                        f"{100 * st['bootstrap_p95']:.1f}%, leave-one-out {100 * st['leave_one_out_max']:.1f}%: "
                        f"{verdict}", fontsize=8, color="k" if ok else "#d62728")
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=150)
        if show or (show is None and path is None and _interactive()):
            plt.show()
        return fig

    # ------------------------------------------------------------------ storage
    def save(self, path) -> None:
        """One .npz with the prior, the specimen fits, the table and the stability summary."""
        arrays = dict(template=self.template, directions=self.directions, frame=self.frame,
                      surfaces=np.zeros(0) if self.surfaces is None else self.surfaces,
                      bootstrap=np.zeros(0) if self.bootstrap is None else self.bootstrap)
        names = list(self.fits)
        for i, n in enumerate(names):
            for k, v in self.fits[n].to_dict().items():
                if k != "settings":
                    arrays[f"fit{i}__{k}"] = np.zeros(0) if v is None else np.asarray(v)
        meta = dict(settings=self.settings, stability=self.stability, names=[str(n) for n in names],
                    fit_settings=[self.fits[n].settings for n in names], table=self.table.reset_index().to_json())
        np.savez_compressed(path, meta=json.dumps(meta, default=_json_default), **arrays)

    @classmethod
    def load(cls, path) -> "ShapePrior":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        fits = {}
        for i, n in enumerate(meta["names"]):
            kw = {k: z[f"fit{i}__{k}"] for k in ShellFit.__dataclass_fields__ if k != "settings"}
            kw["center"] = float(kw["center"])
            for k in ("cylinder", "cylinder_edges"):
                kw[k] = None if kw[k].size == 0 else kw[k]
            fits[n] = ShellFit(**kw, settings=meta["fit_settings"][i])
        from io import StringIO
        table = pd.read_json(StringIO(meta["table"])).set_index("specimen")
        opt = lambda k: None if z[k].size == 0 else z[k]
        return cls(z["template"], z["directions"], z["frame"], fits, table, meta["stability"], meta["settings"],
                   opt("surfaces"), opt("bootstrap"))


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _interactive() -> bool:
    import matplotlib
    return matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")


def _shape_fit(surface, template, q=90.0) -> dict:
    """Compare a fitted surface with the template (both (n_dir, 3) along the same directions).

    The difference is split into size (`scale`, geometric mean of the per-axis scale factors), per-axis stretch
    (`stretch_0..2`, the per-axis least-squares scale factors divided by `scale`: an anisotropic compression, which
    the map corrects) and the remaining shape difference (`deviation`: the q-th percentile over directions of
    |radius / radius of the per-axis scaled template - 1|; tapers, bulges, missing parts)."""
    S, T = np.asarray(surface, float), np.asarray(template, float)
    k = np.maximum((S * T).sum(0) / np.maximum((T * T).sum(0), 1e-30), 1e-12)
    scale = float(np.exp(np.log(k).mean()))
    rel = np.linalg.norm(S, axis=1) / np.maximum(np.linalg.norm(T * k, axis=1), 1e-30) - 1
    out = dict(scale=scale, deviation=float(np.percentile(np.abs(rel), q)))
    out.update({f"stretch_{a}": float(k[a] / scale) for a in range(3)})
    return out


def _verdict(r: dict, settings: dict) -> dict:
    """Does a specimen fit the prior? Problems: shape deviation > shape_tol (not the same shape), per-axis stretch
    beyond max_stretch (strongly compressed / stretched along an axis), too many directions filled in (holes)."""
    probs = []
    if r["deviation"] > settings["shape_tol"]:
        probs.append(f"shape differs by {100 * r['deviation']:.0f}% (> {100 * settings['shape_tol']:.0f}%)")
    st = max(max(r[f"stretch_{a}"], 1 / r[f"stretch_{a}"]) for a in range(3))
    if st > settings["max_stretch"]:
        probs.append(f"stretched / compressed {st:.2f}x along an axis (> {settings['max_stretch']:.2f}x)")
    if r["holes"] > settings["max_holes"]:
        probs.append(f"{100 * r['holes']:.0f}% of the directions without points (> {100 * settings['max_holes']:.0f}%)")
    return dict(fits_prior=not probs, problem="; ".join(probs))


def _resolve_frame(frame, arrays):
    if isinstance(frame, str):
        if frame == "given":
            return np.eye(3)
        if frame != "pca":
            raise ValueError("frame must be 'pca', 'given' or a (3, 3) array")
        F = _principal_frame(arrays)
        X = np.concatenate([a - a.mean(0) for a in arrays])
        ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
        if ev[1] > 0.8 * ev[0]:
            warnings.warn(f"the long axis is poorly defined (second / first principal variance {ev[1] / ev[0]:.2f}"
                          "); give the frame explicitly (frame='given' or a (3, 3) array)", ShapePriorWarning,
                          stacklevel=3)
        return F
    F = np.asarray(frame, float)
    if F.shape != (3, 3) or not np.allclose(F @ F.T, np.eye(3), atol=1e-6):
        raise ValueError("frame must be a (3, 3) orthonormal array (rows = prior axes)")
    return F


def learn_shape_prior(specimens, frame="pca", mirror_axis: int | None = None,
                      axis_names=("axis 0 (long)", "axis 1", "axis 2"), unit: str = "",
                      template_smooth_deg: float = 12.0,
                      n_boot: int = 200, stability_tol: float = 0.05, min_specimens: int = 5,
                      shape_tol: float = 0.10, max_stretch: float = 1.5, max_holes: float = 0.2,
                      max_misfit_fraction: float = 0.25, pair_tol: float | None = None,
                      plot: bool = True, plot_path=None, seed: int = 0, verbose: bool = True,
                      **fit_kw) -> ShapePrior:
    """Learn a common outer shape from specimens that share it in reality, and fit every specimen's surface.

    specimens: {name: points (n, 3)} (or a list), all in one frame with the same orientation (e.g. after
    `align_series`, or in a canonical frame); any unit. frame: 'pca' (the common principal axes, longest first),
    'given' (axis 0 of the input is the long axis) or a (3, 3) orthonormal array whose rows are the prior axes.
    mirror_axis: axis of the prior frame across which the shape is mirror-symmetric (mirror images are added to the
    median), or None. axis_names, unit: labels of the plot (unit of the coordinates, e.g. 'um').
    fit_kw: arguments of ShellFit.fit (n_directions, cap_deg, smooth_deg, quantile, n_slabs,
    cylinder, min_points_direction, max_points).

    Warnings (ShapePriorWarning; nothing is dropped, every specimen is still fitted and can be mapped):
    - shape: every specimen's surface is compared with the prior after removing its size and its per-axis stretch
      (an anisotropic compression, e.g. from sectioning, which the map corrects). A specimen does not fit when the
      remaining shape difference (90th percentile over directions of the relative radius difference) exceeds
      `shape_tol` (a different shape: taper, bulge, missing part, wrong orientation), when it is stretched or
      compressed along an axis by more than `max_stretch`, or when more than `max_holes` of its directions had too
      few points. The specimens do not share one shape (a common shape prior is not appropriate) when more than
      `max_misfit_fraction` of them do not fit, or when two specimens typically (median over all pairs, each pair
      compared like a specimen with the prior) differ by more than `pair_tol`, e.g. a mixture of two shapes (whose
      median prior lies between them, so no specimen deviates much from it). Default pair_tol = sqrt(2) x
      shape_tol: two independently noisy surfaces differ by ~sqrt(2) x as much as one from the median.
    - stability: the prior is learned again from `n_boot` bootstrap resamples of the specimens and with every
      specimen left out; it is stable when there are at least `min_specimens` specimens and the 95th percentile
      (over directions) of the bootstrap spread of the prior radius and the largest leave-one-out change are both
      below `stability_tol` (relative radius; 0.05 = the prior's radius is known to within ~5 %).
    Both are also in the result: prior.table (scale, deviation, holes, fits_prior, leave_one_out_change) and
    prior.stability.

    plot: draw the prior (ShapePrior.plot, returned in prior.figure; shown on interactive backends); plot_path:
    save the plot there (also with plot=False).
    Returns a ShapePrior; map points with prior.map(points, name) (or prior.map(points, fit_points=...) for a new
    specimen, which is checked against the prior the same way)."""
    items = list(specimens.items()) if isinstance(specimens, dict) else list(enumerate(specimens))
    if not items:
        raise ValueError("no specimens")
    names = [n for n, _ in items]
    arrays = [_check_points(P, f"specimen {n}") for n, P in items]
    arrays = [P[np.isfinite(P).all(1)] for P in arrays]
    if mirror_axis is not None and mirror_axis not in (0, 1, 2):
        raise ValueError("mirror_axis must be 0, 1, 2 or None")
    F = _resolve_frame(frame, arrays)
    fits = {n: ShellFit.fit(P @ F.T, **fit_kw) for n, P in zip(names, arrays)}
    D = fits[names[0]].directions
    S = np.stack([fits[n].surface() for n in names])
    Pt = _template(S, D, mirror_axis, template_smooth_deg)
    rt = np.linalg.norm(Pt, axis=1)
    k = len(names)

    crit = dict(shape_tol=shape_tol, max_stretch=max_stretch, max_holes=max_holes)
    rows = []
    for n, P, s in zip(names, arrays, S):
        r = dict(specimen=n, n_points=len(P), **_shape_fit(s, Pt), holes=fits[n].hole_fraction)
        r.update(_verdict(r, crit))
        rows.append(r)
    table = pd.DataFrame(rows).set_index("specimen")
    # pairwise: every specimen against every other (size and per-axis stretch removed, symmetric max); a set of
    # several distinct shapes has a median template between them that no specimen deviates much from, but its
    # pairs do
    pair = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            pair[i, j] = pair[j, i] = max(_shape_fit(S[i], S[j])["deviation"], _shape_fit(S[j], S[i])["deviation"])
    off = pair[~np.eye(k, dtype=bool)].reshape(k, k - 1) if k > 1 else np.zeros((1, 1))
    table["pairwise_deviation"] = np.median(off, 1)
    pair_median = float(np.median(off)) if k > 1 else 0.0

    rng = np.random.default_rng(seed)
    boot = (np.stack([_template(S[rng.integers(k, size=k)], D, mirror_axis, template_smooth_deg)
                      for _ in range(n_boot)]) if k > 1 and n_boot > 0 else None)
    spread = (np.linalg.norm(boot, axis=2) / rt).std(0) if boot is not None else None
    loo = (np.array([np.median(np.abs(np.linalg.norm(_template(np.delete(S, i, 0), D, mirror_axis,
                                                               template_smooth_deg), axis=1) / rt - 1))
                     for i in range(k)]) if k > 1 else None)
    table["leave_one_out_change"] = loo if loo is not None else np.nan
    reasons = []
    if k < min_specimens:
        reasons.append(f"only {k} specimen{'s' if k > 1 else ''} (< {min_specimens})")
    if spread is not None and np.percentile(spread, 95) > stability_tol:
        reasons.append(f"bootstrap spread of the radius {100 * np.percentile(spread, 95):.1f}% "
                       f"(> {100 * stability_tol:.0f}%)")
    if loo is not None and loo.max() > stability_tol:
        reasons.append(f"leaving out {names[int(np.argmax(loo))]} changes the prior by {100 * loo.max():.1f}% "
                       f"(> {100 * stability_tol:.0f}%)")
    misfit = list(table.index[~table["fits_prior"]])
    pair_tol = np.sqrt(2) * shape_tol if pair_tol is None else pair_tol
    shared = len(misfit) <= max_misfit_fraction * k and pair_median <= pair_tol
    stability = dict(stable=not reasons, reasons=reasons, n_specimens=k, shared_shape=bool(shared),
                     pairwise_median=pair_median,
                     misfit_specimens=[str(n) for n in misfit],
                     bootstrap_median=float(np.median(spread)) if spread is not None else float("nan"),
                     bootstrap_p95=float(np.percentile(spread, 95)) if spread is not None else float("nan"),
                     leave_one_out_max=float(loo.max()) if loo is not None else float("nan"),
                     leave_one_out_specimen=str(names[int(np.argmax(loo))]) if loo is not None else "")
    if reasons:
        warnings.warn("shape prior is not stable: " + "; ".join(reasons), ShapePriorWarning, stacklevel=2)
    if misfit:
        detail = "; ".join(f"{n}: {table.loc[n, 'problem']}" for n in misfit)
        warnings.warn(f"{len(misfit)} of {k} specimens do not fit the shape prior ({detail})", ShapePriorWarning,
                      stacklevel=2)
    if not shared:
        why = (f"{len(misfit)} of {k} specimens do not fit the prior" if len(misfit) > max_misfit_fraction * k
               else f"two specimens typically differ in shape by {100 * pair_median:.0f}% "
                    f"(> {100 * pair_tol:.0f}%)")
        warnings.warn(f"the specimens do not share one shape ({why}): a common shape prior is not appropriate "
                      "(or the specimens are not aligned / oriented the same way)", ShapePriorWarning, stacklevel=2)

    fit_settings = dict(fits[names[0]].settings)
    settings = dict(fit=fit_settings, mirror_axis=mirror_axis, axis_names=list(axis_names), unit=unit,
                    template_smooth_deg=template_smooth_deg, interp_deg=fit_settings["smooth_deg"] / 2,
                    n_boot=n_boot, stability_tol=stability_tol, min_specimens=min_specimens,
                    shape_tol=shape_tol, max_stretch=max_stretch, max_holes=max_holes,
                    max_misfit_fraction=max_misfit_fraction, pair_tol=float(pair_tol), seed=seed)
    prior = ShapePrior(Pt, D, F, fits, table, stability, settings, S, boot)
    if verbose:
        e = prior.extent
        print(f"shape prior from {k} specimens: {e[0]:.4g} x {e[1]:.4g} x {e[2]:.4g} {unit} ({', '.join(axis_names)}); "
              f"bootstrap spread p95 {100 * stability['bootstrap_p95']:.1f}%, leave-one-out max "
              f"{100 * stability['leave_one_out_max']:.1f}% -> {'stable' if stability['stable'] else 'NOT stable'}"
              f"; {k - len(misfit)} / {k} specimens fit the prior", flush=True)
    if plot or plot_path is not None:
        prior.figure = prior.plot(plot_path, show=None if plot else False)
        if not plot:
            import matplotlib.pyplot as plt
            plt.close(prior.figure)
            prior.figure = None
    return prior
