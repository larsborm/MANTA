"""Alignment of a series of 3D specimens (e.g. a time course) to each other."""
from __future__ import annotations

import os

import anndata as ad
import numpy as np
import pandas as pd


def _pair(src_xyz, src_expr, src_lab, tgt_xyz, tgt_expr, tgt_lab, joint_kw):
    """rigid_joint of one source onto one target (each in its own frame); returns (R, t, s, agreement, ratio)."""
    from ..api._alignment import rigid_joint

    def view(X, E, L):
        v = ad.AnnData(X=np.zeros((len(X), 1), np.float32))
        v.obsm["spatial_manta"], v.obsm["expr"] = np.asarray(X, float), np.asarray(E, float)
        if L is not None:
            v.obs["label"] = np.asarray(L).astype(str)
        return v
    S, T = view(src_xyz, src_expr, src_lab), view(tgt_xyz, tgt_expr, tgt_lab)
    rigid_joint(S, T, spatial_key="spatial_manta", expression_key="expr",
                label_key=None if src_lab is None else "label", progress=False, **joint_kw)
    r = S.uns["rigid_alignment"]
    scan = r.get("scan") or {}
    return (np.asarray(r["R"], float), np.asarray(r["t"], float), float(r["s"]),
            float(scan.get("agreement", np.nan)), float(scan.get("peak_ratio", np.nan)))


def _pair_job(args):
    return _pair(*args)


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _worker_init(sys_path, stubs):
    """Worker start: the parent's import path and its stand-ins for missing optional modules (if any)."""
    import sys
    from unittest.mock import MagicMock
    for p in reversed(sys_path):
        if p not in sys.path:
            sys.path.insert(0, p)
    for name in stubs:
        sys.modules.setdefault(name, MagicMock())


def align_series(specimens: dict, order: list, anchor: str, anchor_transform=None, spatial_key: str = "spatial_3d",
                 expression_key: str | None = None, label_key: str | None = None, reference_of: dict | None = None,
                 n_jobs: int = 1, threads_per_job: int = 2, verbose: bool = True, shape_prior=False,
                 **joint_kw):
    """Rigid transforms that place every specimen of a series in the frame of the anchor specimen.

    specimens: {name: AnnData} with 3D coordinates in obsm[spatial_key] (each specimen in its own frame), a shared
    expression representation (obsm[expression_key], or X) and optionally labels (obs[label_key]).
    order: the names in series order (e.g. by age). Every specimen is aligned onto its neighbour in `order` on the
    anchor's side (or onto reference_of[name]) with `manta.align.rigid_joint` in 3D (rotation scan over principal-axis
    candidates + OT refinement, proper rotations only), so each alignment is between the most similar specimens;
    the pair transforms are then composed outward from the anchor. The pairs are independent (each is computed in
    the two specimens' own frames), so n_jobs > 1 runs them in parallel processes (threads_per_job BLAS threads
    each). On a GPU (rigid_joint device, default 'auto') a pair takes seconds and n_jobs = 1 is usually fastest;
    on the CPU (device=None) parallel processes pay off.
    anchor_transform: (R, t) of the anchor into the common frame (default identity).
    joint_kw: arguments of rigid_joint (e.g. roll_step, max_shift, n_refine, sigmas, max_points, label_ignore,
    device).
    shape_prior: False (default), True or a dict of `learn_shape_prior` arguments: after the alignment, learn a
    common outer shape from all aligned specimens (see `learn_shape_prior`: warns when the prior is not stable or
    when specimens do not have its shape; plots it, plot_path= saves the plot). Map points with
    prior.map(points, name).

    Returns ({name: (R, t)} with x -> R x + t into the common frame (R includes the scale if allow_scaling), table
    per specimen: the specimen it was aligned onto, the agreement of the chosen pose and the best agreement of a
    clearly different pose); with shape_prior also the ShapePrior: (placed, table, prior)."""
    R0, t0 = (np.eye(3), np.zeros(3)) if anchor_transform is None else (np.asarray(anchor_transform[0], float),
                                                                         np.asarray(anchor_transform[1], float))
    a = order.index(anchor)
    onto = {order[i]: order[i - 1] for i in range(a + 1, len(order))}
    onto.update({order[i]: order[i + 1] for i in range(a - 1, -1, -1)})
    onto.update(reference_of or {})

    def data(name):
        s = specimens[name]
        E = s.X if expression_key is None else s.obsm[expression_key]
        E = E.toarray() if hasattr(E, "toarray") else np.asarray(E)
        return (np.asarray(s.obsm[spatial_key], float), np.asarray(E, float),
                None if label_key is None else np.asarray(s.obs[label_key]).astype(str))

    names = [n for n in order if n != anchor]
    jobs = [(*data(n), *data(onto[n]), joint_kw) for n in names]
    if n_jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
        old = {k: os.environ.get(k) for k in keys}
        os.environ.update({k: str(threads_per_job) for k in keys})      # inherited by the spawned workers
        try:
            import sys
            from unittest.mock import MagicMock
            # CPU workers are forked (they inherit the loaded modules); GPU workers must be spawned (CUDA)
            on_gpu = joint_kw.get("device", "auto") not in (None, "cpu") and _gpu_available()
            stubs = [k for k, m in sys.modules.items() if isinstance(m, MagicMock)]
            ctx = mp.get_context("spawn" if on_gpu else "fork")
            with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=_worker_init,
                                     initargs=(list(sys.path), stubs)) as ex:
                results = list(ex.map(_pair_job, jobs))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    else:
        results = [_pair_job(j) for j in jobs]
    rel = dict(zip(names, results))

    placed = {anchor: (R0, t0)}

    def place(name, stack=()):
        if name in placed:
            return placed[name]
        if name in stack:
            raise ValueError(f"reference cycle at {name}")
        Rt, tt = place(onto[name], stack + (name,))
        R, t, s = rel[name][:3]
        placed[name] = (Rt @ (s * R), Rt @ t + tt)
        return placed[name]

    rows = [{"specimen": anchor, "onto": "(anchor)", "agreement": np.nan, "alternative_agreement": np.nan,
             "scale": np.nan}]
    for n in names:
        place(n)
        _, _, s, agr, ratio = rel[n]
        rows.append({"specimen": n, "onto": onto[n], "agreement": agr, "alternative_agreement": ratio * agr,
                     "scale": s})
        if verbose:
            print(f"{n} onto {onto[n]}: agreement {agr:.3f} (clearly different pose {ratio * agr:.3f})", flush=True)
    table = pd.DataFrame(rows).set_index("specimen").loc[order]
    if not shape_prior:
        return placed, table
    from ._shape import learn_shape_prior
    aligned = {n: data(n)[0] @ placed[n][0].T + placed[n][1] for n in order}
    kw = dict(shape_prior) if isinstance(shape_prior, dict) else {}
    kw.setdefault("verbose", verbose)
    return placed, table, learn_shape_prior(aligned, **kw)
