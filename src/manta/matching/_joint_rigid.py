"""Rigid alignment that optimises correspondences and transform jointly.

The voxel method (`manta.align.rigid`) first links every source voxel to its most similar target voxel by expression
alone, then asks RANSAC to find the largest group of links that agree on one transform. When many voxels look alike
(e.g. ectoderm all around a section) most links are wrong and RANSAC can lock onto a wrong pose.

Here no hard links are made:

1. `_rotation_scan` (2D only): exhaustive search over rotation angles; for every angle all translations are scored at
   once with an FFT cross-correlation of blurred expression images. The score of a pose is the summed expression
   similarity of all overlapping cells, so every cell votes and the result is the global optimum on the angle /
   pixel grid.
2. `_ot_refine` (any dimension): alternate an unbalanced entropic optimal-transport coupling, with a cost that fuses
   spatial distance (in the current pose) and expression dissimilarity, with a weighted Kabsch fit on all coupled
   pairs. The spatial length scale anneals from coarse to fine.
"""
import numpy as np

from scipy import ndimage
from typing import Optional, Sequence

from ..old.alignment._rigid import _kabsch_umeyama, _apply_transform


def _unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def _rotation_2d(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _angle_deg(R: np.ndarray) -> float:
    """Signed angle (2D) or axis-angle magnitude (3D) of a rotation matrix, in degrees."""
    if R.shape[0] == 2:
        return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def _scan_features(
    src_expr: np.ndarray,
    tgt_expr: np.ndarray,
    n_features: int,
    max_fit: int = 20000,
    seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-normalise the expression of both sets and project onto the top `n_features` principal axes of the
    pooled unit vectors. Inner products of the projections approximate the cosine similarity of the cells."""
    fs, ft = _unit(np.asarray(src_expr, float)), _unit(np.asarray(tgt_expr, float))
    if fs.shape[1] <= n_features:
        return fs, ft

    pooled = np.concatenate([fs, ft])
    rng = np.random.default_rng(seed)
    if len(pooled) > max_fit:
        pooled = pooled[rng.choice(len(pooled), max_fit, replace=False)]

    # uncentred: we want to preserve inner products, not variance around the mean
    _, _, Vt = np.linalg.svd(pooled, full_matrices=False)
    V = Vt[:n_features].T
    return fs @ V, ft @ V


def _raster(
    pts: np.ndarray,
    feats: np.ndarray,
    origin: np.ndarray,
    n: int,
    px: float,
    sigma_px: float
) -> np.ndarray:
    """Sum per-point features into a (C, n, n) image with pixel size `px`, then Gaussian blur."""
    ij = np.floor((pts - origin) / px).astype(np.int64)
    ok = (ij >= 0).all(axis=1) & (ij < n).all(axis=1)
    flat = ij[ok, 0] * n + ij[ok, 1]

    img = np.zeros((feats.shape[1], n * n), np.float32)
    for c in range(feats.shape[1]):
        img[c] = np.bincount(flat, weights=feats[ok, c], minlength=n * n)

    return ndimage.gaussian_filter(img.reshape(-1, n, n), (0, sigma_px, sigma_px))


def _rotation_scan(
    source_pts: np.ndarray,
    source_feats: np.ndarray,
    target_pts: np.ndarray,
    target_feats: np.ndarray,
    angles: Sequence[float],
    pixel_size: float = 5.0,
    sigma: float = 10.0,
    peak_separation: float = 30.0
) -> dict:
    """Global 2D rigid search. For every angle the source is rotated about its centroid; the cross-correlation
    cc[d] = sum_p <S(p), T(p + d)> of the blurred feature images is computed for all shifts d by FFT.
    Returns R, t (x -> R x + t), the best angle, the best score per angle and `peak_ratio`: the best score at
    angles more than `peak_separation` deg away from the best angle, divided by the best score. Near 1 = a
    competing pose scores almost as well (ambiguous, e.g. a small round end section); low = one clear pose."""
    src = np.asarray(source_pts, float)
    tgt = np.asarray(target_pts, float)
    if src.shape[1] != 2:
        raise ValueError("the rotation scan is implemented for 2D coordinates only; pass `init` for 3D")

    cs, ct = src.mean(axis=0), tgt.mean(axis=0)
    radius = max(np.linalg.norm(src - cs, axis=1).max(), np.linalg.norm(tgt - ct, axis=1).max()) + 3 * sigma

    # image side: room for both clouds and every shift between them without wrap-around
    n = int(2 ** np.ceil(np.log2(4 * radius / pixel_size)))
    origin = -np.full(2, n * pixel_size / 2)
    sigma_px = sigma / pixel_size

    tgt_fft = np.fft.rfft2(_raster(tgt - ct, target_feats, origin, n, pixel_size, sigma_px))

    angles = np.asarray(angles, float)
    scores = np.empty(len(angles))
    shifts = np.empty((len(angles), 2))
    for a_i, ang in enumerate(angles):
        R = _rotation_2d(ang)
        src_fft = np.fft.rfft2(_raster((src - cs) @ R.T, source_feats, origin, n, pixel_size, sigma_px))
        cc = np.fft.irfft2((np.conj(src_fft) * tgt_fft).sum(axis=0), s=(n, n))

        k = np.unravel_index(np.argmax(cc), cc.shape)
        scores[a_i] = cc[k]
        shifts[a_i] = ((np.array(k) + n // 2) % n - n // 2) * pixel_size  # signed shift

    best = int(np.argmax(scores))
    R = _rotation_2d(angles[best])
    t = ct + shifts[best] - R @ cs  # x -> R (x - cs) + ct + shift

    away = np.abs((angles - angles[best] + 180.0) % 360.0 - 180.0) > peak_separation
    peak_ratio = float(scores[away].max() / scores[best]) if away.any() and scores[best] > 0 else np.nan

    return {"R": R, "t": t, "s": 1.0, "angle": float(angles[best]), "angles": angles, "scores": scores,
            "peak_ratio": peak_ratio}


def _principal_axes(X: np.ndarray) -> np.ndarray:
    """Columns = principal axes of the centred points (longest first), right-handed."""
    B = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[2].T
    if np.linalg.det(B) < 0:
        B[:, 2] *= -1
    return B


def _rotation_about_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])


def _rotation_candidates_3d(source_pts: np.ndarray, target_pts: np.ndarray, roll_step: float = 30.0) -> list:
    """Proper 3D rotations that put the source's longest principal axis on the target's (both directions), each
    turned about that axis in `roll_step` steps: 2 x 360 / roll_step candidates."""
    Bs, Bt = _principal_axes(source_pts), _principal_axes(target_pts)
    out = []
    for flip in (False, True):
        F = np.diag([-1.0, -1.0, 1.0]) if flip else np.eye(3)
        for roll in np.arange(0.0, 360.0, roll_step):
            out.append({"axis_flip": flip, "roll_deg": float(roll), "R": Bt @ _rotation_about_x(roll) @ F @ Bs.T})
    return out


def _raster_3d(pts, feats, n, voxel, sigma_vox):
    """Sum per-point features (+ an occupancy channel) into a (C + 1, n, n, n) image centred on 0, then blur."""
    G = np.c_[feats, np.ones(len(feats), np.float32)]
    ijk = np.floor(pts / voxel + n / 2).astype(np.int64)
    ok = ((ijk >= 0) & (ijk < n)).all(axis=1)
    flat = (ijk[ok, 0] * n + ijk[ok, 1]) * n + ijk[ok, 2]
    img = np.stack([np.bincount(flat, weights=G[ok, c], minlength=n ** 3) for c in range(G.shape[1])])
    return ndimage.gaussian_filter(img.reshape(-1, n, n, n).astype(np.float32), (0, sigma_vox, sigma_vox, sigma_vox))


def _raster_3d_torch(pts, feats, n, voxel, sigma_vox, device):
    """`_raster_3d` with torch on `device`: scatter-add, then a separable Gaussian blur (truncated at 4 sigma)."""
    import torch
    import torch.nn.functional as F
    G = torch.as_tensor(np.c_[feats, np.ones(len(feats))], dtype=torch.float32, device=device)
    ijk = torch.as_tensor(np.floor(np.asarray(pts) / voxel + n / 2).astype(np.int64), device=device)
    ok = ((ijk >= 0) & (ijk < n)).all(dim=1)
    flat = (ijk[ok, 0] * n + ijk[ok, 1]) * n + ijk[ok, 2]
    C = G.shape[1]
    img = torch.zeros((C, n ** 3), dtype=torch.float32, device=device)
    img.index_add_(1, flat, G[ok].T.contiguous())
    img = img.reshape(1, C, n, n, n)
    r = int(4 * sigma_vox + 0.5)
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma_vox) ** 2)
    k = k / k.sum()
    for shape, pad in (((r * 2 + 1, 1, 1), (0, 0, 0, 0, r, r)), ((1, r * 2 + 1, 1), (0, 0, r, r, 0, 0)),
                       ((1, 1, r * 2 + 1), (r, r, 0, 0, 0, 0))):
        w = k.reshape(1, 1, *shape).repeat(C, 1, 1, 1, 1)
        img = F.conv3d(F.pad(img, pad, mode="reflect"), w, groups=C)
    return img[0]


def _rotation_scan_3d(
    source_pts: np.ndarray,
    source_feats: np.ndarray,
    target_pts: np.ndarray,
    target_feats: np.ndarray,
    roll_step: float = 30.0,
    voxel_size: float = 12.0,
    sigma_vox: float = 1.0,
    max_shift: Optional[float] = None,
    device=None
) -> list:
    """Global 3D rigid search over `_rotation_candidates_3d`. For every candidate rotation (about the source
    centroid) all translations are scored at once by the normalised FFT cross-correlation of blurred 3D feature
    images (voxel `voxel_size`; shifts limited to `max_shift`, default unlimited). Returns the candidates sorted by
    score, each with R, t (x -> R x + t) and `scan_score`. device: None = numpy, else torch on that device."""
    src, tgt = np.asarray(source_pts, float), np.asarray(target_pts, float)
    cs, ct = src.mean(axis=0), tgt.mean(axis=0)
    radius = max(np.linalg.norm(src - cs, axis=1).max(), np.linalg.norm(tgt - ct, axis=1).max())
    span = 2 * radius + (2 * max_shift if max_shift is not None else 2 * radius) + 6 * sigma_vox * voxel_size
    n = int(2 ** np.ceil(np.log2(span / voxel_size)))

    shifts = ((np.indices((n, n, n)).reshape(3, -1).T + n // 2) % n - n // 2) * voxel_size
    allowed = (np.linalg.norm(shifts, axis=1) <= max_shift) if max_shift is not None else np.ones(len(shifts), bool)
    cands = _rotation_candidates_3d(src, tgt, roll_step)
    dev = _torch_device(device)

    if dev is None:
        T = _raster_3d(tgt - ct, target_feats, n, voxel_size, sigma_vox)
        T_norm = np.sqrt((T ** 2).sum())
        T_fft = np.fft.rfftn(T, axes=(1, 2, 3))
        scores = []
        for cand in cands:
            S = _raster_3d((src - cs) @ cand["R"].T, source_feats, n, voxel_size, sigma_vox)
            cc = np.fft.irfftn((np.conj(np.fft.rfftn(S, axes=(1, 2, 3))) * T_fft).sum(axis=0), s=(n, n, n)).ravel()
            scores.append(np.where(allowed, cc, -np.inf) / (np.sqrt((S ** 2).sum()) * T_norm + 1e-12))
    else:
        import torch
        T = _raster_3d_torch(tgt - ct, target_feats, n, voxel_size, sigma_vox, dev)
        T_norm = torch.sqrt((T ** 2).sum())
        T_fft = torch.fft.rfftn(T, dim=(1, 2, 3))
        allowed_t = torch.as_tensor(allowed, device=dev)
        scores = []
        for cand in cands:
            S = _raster_3d_torch((src - cs) @ cand["R"].T, source_feats, n, voxel_size, sigma_vox, dev)
            cc = torch.fft.irfftn((torch.conj(torch.fft.rfftn(S, dim=(1, 2, 3))) * T_fft).sum(dim=0),
                                  s=(n, n, n)).reshape(-1)
            cc = torch.where(allowed_t, cc, torch.tensor(-float("inf"), device=dev))
            scores.append((cc / (torch.sqrt((S ** 2).sum()) * T_norm + 1e-12)).cpu().numpy())

    out = []
    for cand, cc in zip(cands, scores):
        k = int(np.argmax(cc))
        out.append({**cand, "t": ct + shifts[k] - cand["R"] @ cs, "scan_score": float(cc[k])})
    out.sort(key=lambda c: -c["scan_score"])
    return out


def _label_agreement(P, p_lab, Q, q_lab, radius: float, ignore=()) -> float:
    """Fraction of points P whose nearest point in Q (within `radius`) has the same label."""
    from scipy.spatial import cKDTree
    keep = ~np.isin(p_lab, list(ignore))
    if not keep.any():
        return float("nan")
    d, i = cKDTree(Q).query(P[keep])
    return float(np.mean((d < radius) & (q_lab[i] == p_lab[keep])))


def _expression_agreement(P, p_expr, Q, q_expr, radius: float) -> float:
    """Mean expression cosine between each point of P and its nearest point in Q (0 beyond `radius`)."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(Q).query(P)
    return float(np.mean(np.where(d < radius, (_unit(p_expr) * _unit(q_expr[i])).sum(axis=1), 0.0)))


def _lse(M: np.ndarray, axis: int) -> np.ndarray:
    m = M.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(M - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _dense_unbalanced_sinkhorn(
    cost: np.ndarray,
    epsilon: float,
    rho: float,
    n_iters: int = 30,
    potentials: Optional[tuple[np.ndarray, np.ndarray]] = None
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Entropic unbalanced OT with uniform marginals and KL marginal relaxation `rho` (log domain, float32).
    A small `rho` lets points without a partner stay unmatched. `potentials` warm-starts the dual variables.
    Returns the coupling P (n, m) and the potentials (f, g)."""
    n, m = cost.shape
    la, lb = np.float32(-np.log(n)), np.float32(-np.log(m))
    if potentials is None:
        f, g = np.zeros(n, np.float32), np.zeros(m, np.float32)
    else:
        f, g = potentials

    eps = np.float32(epsilon)
    k = np.float32(rho / (rho + epsilon))
    C = (cost / epsilon).astype(np.float32)

    for _ in range(n_iters):
        f = -k * eps * _lse(g[None] / eps - C + lb, axis=1)
        g = -k * eps * _lse(f[:, None] / eps - C + la, axis=0)

    P = np.exp(f[:, None] / eps + g[None] / eps - C + la + lb)
    return P, (f, g)


def _torch_device(device):
    """None -> None (numpy on the CPU); 'auto' -> 'cuda' when a GPU is available, else None; otherwise as given."""
    if device is None:
        return None
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else None
    return device


def _sinkhorn_torch(C, epsilon, rho, n_iters, potentials, la, lb):
    """`_dense_unbalanced_sinkhorn` on a torch tensor C = cost / epsilon (float32, on any device)."""
    import torch
    f, g = (torch.zeros(C.shape[0], device=C.device), torch.zeros(C.shape[1], device=C.device)) \
        if potentials is None else potentials
    k = rho / (rho + epsilon)
    for _ in range(n_iters):
        f = -k * epsilon * torch.logsumexp(g[None] / epsilon - C + lb, dim=1)
        g = -k * epsilon * torch.logsumexp(f[:, None] / epsilon - C + la, dim=0)
    return torch.exp(f[:, None] / epsilon + g[None] / epsilon - C + la + lb), (f, g)


def _ot_refine(
    source_pts: np.ndarray,
    source_expr: np.ndarray,
    target_pts: np.ndarray,
    target_expr: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    s: float = 1.0,
    sigmas: Sequence[float] = (40, 25, 15, 10, 6),
    alpha: float = 3.0,
    epsilon: float = 0.05,
    rho: float = 0.5,
    n_inner: int = 3,
    n_sinkhorn_iters: int = 30,
    max_points: int = 1500,
    allow_scaling: bool = False,
    generator: Optional[np.random.Generator] = None,
    progress=None,
    device=None
) -> dict:
    """Alternate (1) the coupling P = unbalanced OT with cost |T(x_i) - y_j|^2 / sigma^2 + alpha (1 - cos(e_i, e_j))
    and (2) the weighted Kabsch fit of T on all pairs (i, j) with weight P_ij, for sigma in `sigmas` (coarse to fine).
    Up to `max_points` points per set are used (random subset; the dense coupling is max_points^2).
    device: None = numpy; a torch device ('cuda', 'auto') computes the couplings with torch there (the Kabsch fit
    stays in float64 numpy)."""
    generator = np.random.default_rng() if generator is None else generator
    src, tgt = np.asarray(source_pts, float), np.asarray(target_pts, float)
    i_s = generator.choice(len(src), min(len(src), max_points), replace=False)
    i_t = generator.choice(len(tgt), min(len(tgt), max_points), replace=False)

    X, Y = src[i_s], tgt[i_t]
    cos = _unit(np.asarray(source_expr, float)[i_s]) @ _unit(np.asarray(target_expr, float)[i_t]).T
    cost_expr = alpha * (1.0 - cos)

    dev = _torch_device(device)
    if dev is not None:
        import torch
        Y_t = torch.as_tensor(Y, dtype=torch.float32, device=dev)
        ce_t = torch.as_tensor(cost_expr, dtype=torch.float32, device=dev)
        cos_t = torch.as_tensor(cos, dtype=torch.float32, device=dev)
        la, lb = -float(np.log(len(X))), -float(np.log(len(Y)))

    potentials, history = None, []
    for sigma in sigmas:
        for _ in range(n_inner):
            TX = _apply_transform(X, R, t, s)
            if dev is None:
                cost = ((TX[:, None] - Y[None]) ** 2).sum(axis=-1) / sigma ** 2 + cost_expr
                P, potentials = _dense_unbalanced_sinkhorn(cost, epsilon, rho, n_sinkhorn_iters, potentials)
                w = P.sum(axis=1).astype(float)
                Y_bar = (P @ Y) / (w[:, None] + 1e-30)
            else:
                TX_t = torch.as_tensor(TX, dtype=torch.float32, device=dev)
                C = (torch.cdist(TX_t, Y_t) ** 2 / sigma ** 2 + ce_t) / epsilon
                P_t, potentials = _sinkhorn_torch(C, epsilon, rho, n_sinkhorn_iters, potentials, la, lb)
                w_t = P_t.sum(dim=1)
                w = w_t.double().cpu().numpy()
                Y_bar = ((P_t @ Y_t) / (w_t[:, None] + 1e-30)).double().cpu().numpy()

            # for a rigid fit, all (i, j, P_ij) pairs are equivalent to each source point paired with its
            # P-weighted mean partner, weighted by its transported mass
            R, t, s = _kabsch_umeyama(X, Y_bar, weights=w + 1e-12, allow_scaling=allow_scaling)

        if dev is None:
            mass, coupled_cos = float(P.sum()), float((P * cos).sum())
        else:
            mass, coupled_cos = float(P_t.sum()), float((P_t * cos_t).sum())
        history.append({
            "sigma": float(sigma),
            "rotation_deg": _angle_deg(R),
            "transported_mass": mass,
            "median_residual": float(np.median(np.linalg.norm(Y_bar - _apply_transform(X, R, t, s), axis=1))),
            "mean_cosine_sim": coupled_cos / max(mass, 1e-30),
        })
        if progress is not None:
            progress(f"OT sigma {sigma:g}")

    return {"R": R, "t": t, "s": s, "history": history}
