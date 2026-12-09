# Changelog

## Branch `3D_reconstruction_lars`

All changes on this branch relative to `main` (upstream PolyRocketMatt/MANTA), newest last. Each entry says what
changed, why, and how mature it is. **Everything here still needs validation** beyond the data it was developed on
(Drosophila embryo time course, serial sections): only the shape prior has tests (`tests/`), and the defaults
were tuned on that dataset.

Maturity levels used below: *prototype* (works on the development data, API may change), *used* (in use for a full
dataset, checked there), *validated* (checked on independent data / benchmarks) - nothing is *validated* yet.

### 1. Joint rigid alignment: rotation scan + optimal-transport refinement (replaces voxel matching + RANSAC)

New aligner `manta.align.rigid_joint(source, target, ...)`, an alternative to `manta.align.rigid` for 2D sections.

**Why.** `manta.align.rigid` first links every source voxel to its most similar target voxel by expression alone and
then lets RANSAC find the largest group of links that agree on one transform. When many voxels look alike (e.g.
ectoderm all around a section) most links are wrong and RANSAC can lock onto a wrong pose; for small sections there
are often too few matches and MANTA silently returns the identity.

**How it works** (`src/manta/matching/_joint_rigid.py`):
- `_scan_features`: the expression of both sets is unit-normalised and projected on `n_scan_features` shared
  uncentred principal axes, so inner products approximate cosine similarities.
- `_rotation_scan` (2D): for every angle in `angles` (default 0, 2, ..., 358 deg) the source is rotated about its
  centroid, both sets are rasterised into blurred expression images (pixel `scan_pixel_size`, Gaussian
  `scan_sigma`), and ALL translations are scored at once by FFT (phase-space) cross-correlation. The best
  (angle, shift) on that grid is the start pose: every cell votes, no hard links, no RANSAC. `peak_ratio` = best
  score more than 30 deg away / chosen score (near 1 = ambiguous rotation, e.g. a small round section).
- `_ot_refine` (any dimension): alternates an unbalanced entropic optimal-transport coupling
  (`_dense_unbalanced_sinkhorn`, log domain, warm-started; cost = |T(x) - y|^2 / sigma^2 + alpha (1 - cosine);
  `rho` sets how much mass may stay unmatched, `epsilon` the entropic blur) with a weighted Kabsch(-Umeyama) fit of
  all coupled pairs, the length scale annealing over `sigmas` (default 40, 25, 15, 10, 6). `max_points` subsamples
  each set. `allow_scaling` optional.
- `init=(R, t, s)` skips the scan and starts the refinement there (required in 3D).

**API / outputs** (`src/manta/api/_alignment.py`, `src/manta/align.py`):
- `manta.align.rigid_joint` stores its result like `rigid`: `source.uns['rigid_alignment']` with `R`, `t`, `s`
  (x -> s R x + t), `aligned_pts`, `history` (per sigma: rotation, transported mass, median residual, coupled cosine),
  `method='joint'` and `scan` (angles, scores, best angle, `peak_ratio`); `source.obsm['rigid']`.
- `manta.plot.rigid_joint_history(adata)` (`src/manta/plotting/_history.py`, exported in `src/manta/plot.py`): the
  scan score per angle and the refinement per sigma; `manta.plot.rigid_history` dispatches to it for
  `method='joint'` results.

**Maturity: used.** Aligns every section pair of the 27 embryo reconstructions. On the development sample it matched
`manta.align.rigid` on the middle sections and fixed a pair where `rigid` was 60 deg off. Not benchmarked against
`rigid` on other tissues or platforms; `peak_ratio` as an ambiguity measure is not calibrated.

### 2. 3D reconstruction from serial sections (`manta.reconstruction`)

New subpackage `src/manta/reconstruction/` with one entry point,
`manta.reconstruction.reconstruct(adata, section_key, z_key, spatial_key, ...)`, which places all cells of a serially
sectioned specimen in one 3D frame and writes `adata.obsm['spatial_manta_3d']`. Full description:
`docs/development/3D_reconstruction.md`.

Pipeline:
1. **Embedding** (`_features.py`): one PCA of the z-scored expression of all cells, shared by every section (or an
   existing embedding via `embedding_key`).
2. **Chain** (`_chain.py`): every section onto its neighbour with `manta.align.rigid_joint`; the centroid overlay is
   kept as a fallback candidate, chosen by label agreement (`label_key`) or expression agreement; fits composed
   outward from the anchor (largest section in the middle half).
3. **Joint rigid refinement** (`_joint.py`): all poses refined together against all section pairs within `max_dz`
   (default 2.05 x section spacing; weight spacing / dz): unbalanced entropic OT couplings between the cells of each
   pair (warm-started Sinkhorn from `matching/_joint_rigid.py`) alternated with Gauss-Newton steps on all poses,
   sigma 25 -> 6 um, anchor fixed.
4. **End sections** (`_ends.py`): the end zones (from each end inward, the run of sections with fewer than 0.4 x the
   robust maximum cell count) are re-placed from the inside outward against a prediction: the expression +
   occupancy images of the inner neighbours extrapolated one step along z (`weight` 0.5, `n_predict` 2), full
   rotation x translation scan by FFT normalised cross-correlation. Ambiguous rotations default to the common imaging
   orientation of the large sections (`orient_margin` 0.1: the half turn is used only with clear evidence). Move
   rules: score gain > 0.02 and pose change > 5 um / 5 deg, plain neighbour match may drop by at most 0.05; then a
   short joint rigid polish. Per-section log in `Reconstruction.end_log`.
5. **Warp** (`_warp.py`): one smooth bilinear displacement field per section (20 um grid), all sections in one sparse
   solve, second-order data term (pull to the z-weighted interpolation of the partners below and above, so a taper
   is kept), bending + membrane + shrink regularisers, common scale removed afterwards.

API: `reconstruct`, `Reconstruction` (stacks of every stage, `final`, `end_log`, `sections()`, `xyz()`),
`SectionStack` / `Similarity` (per-section poses, `xy`, `xyz`, `table`, `save` / `load_transforms`), and the steps
`chain`, `fit_pair`, `refine_rigid`, `end_zone`, `predict_and_place`, `place_end_sections`, `refine_warp`,
`WarpedStack`. `manta/__init__.py` imports the subpackage.

**Maturity: used.** Reconstructs all 27 embryos of the development dataset. Evaluated there with held-out genes
(cross-section prediction; better than both earlier reconstructions in 27 / 27 embryos) and, for the end sections,
with a synthetic re-slicing benchmark (clean stacks: end-section error about 29 -> 12 um). Known weak points: end
sections next to damaged or partial sections can still be misplaced, damaged interior sections are not detected,
and all defaults (end zone 0.4, move rules, warp weights) were tuned on this one dataset.

### 3. 3D rotation scan in `rigid_joint`, alignment of specimen series (`align_series`), GPU, dependencies

- `manta.align.rigid_joint` now also aligns two 3D point sets without a start pose (`init`). Rotation candidates:
  the longest principal axes of both sets matched in both directions, the source turned about that axis in
  `roll_step` steps; every candidate and translation (within `max_shift`) scored by the normalised FFT
  cross-correlation of blurred 3D expression images (`voxel_size`); the best `n_refine` candidates refined by the
  OT refinement and the one with the highest agreement kept (same label of the nearest point within
  `agreement_radius` with `label_key` / `label_ignore`, otherwise the mean expression cosine of the nearest points).
  `uns['rigid_alignment']['scan']` lists all candidates; `peak_ratio` = agreement of the best clearly different
  pose (> 20 deg) / chosen. The 2D path is unchanged. (`matching/_joint_rigid.py`: `_principal_axes`,
  `_rotation_candidates_3d`, `_raster_3d`, `_rotation_scan_3d`, `_label_agreement`, `_expression_agreement`.)
- `manta.reconstruction.align_series(specimens, order, anchor, ...)`: places a series of 3D specimens (e.g. a time
  course) in one frame by aligning every specimen onto its neighbour in the series on the anchor's side, then
  composing the pair transforms outward from the anchor (`src/manta/reconstruction/_series.py`). The pairs are
  independent (computed in the two specimens' own frames), so `n_jobs > 1` runs them in parallel processes
  (`threads_per_job` BLAS threads each; CPU workers are forked, GPU workers spawned). Documented in
  `docs/development/3D_reconstruction.md`.
- GPU: `rigid_joint(device='auto')` (new default) runs the unbalanced Sinkhorn couplings of the OT refinement and the
  3D rotation scan with torch on the GPU when one is available, else with numpy on the CPU (`device=None` forces
  numpy, any torch device can be given). Same algorithm in float32; the Kabsch fits stay in float64 numpy.
  (`matching/_joint_rigid.py`: `_torch_device`, `_sinkhorn_torch`, `_raster_3d_torch`, `device` argument of
  `_ot_refine` and `_rotation_scan_3d`.) One 3D pair of ~15,000-cell specimens: 73 s on the CPU, 1.5 s on the GPU,
  identical pose.
- Dependencies unified: `pyproject.toml` is the single list of MANTA's Python dependencies (numpy, scipy, pandas,
  anndata, scikit-learn, matplotlib, tqdm, umap-learn, torch, torch_geometric; optional extra `rapids` = concord-sc),
  with a setuptools build section so `pip install -e .` works; `requires-python` >= 3.11. `manta.yml` (previously an
  explicit conda lock list without the pip packages, so torch / anndata were missing) is now a conda environment
  file: Python 3.12, the optional RAPIDS GPU stack from conda (cuml, cupy, rapids-singlecell) and MANTA installed
  from `pyproject.toml` (`pip install -e .[rapids]`).

**Maturity: prototype / used.** The 3D `rigid_joint` and `align_series` aligned the 27 embryos of a time course;
chaining pair alignments accumulates errors along a long series, so that project now orients its specimens with a
dataset-specific method and keeps `align_series` as an option. The GPU path gave the identical pose on the tested
pair (73 s -> 1.5 s); it was not compared over many pairs. The unified environment (`pyproject.toml`, `manta.yml`)
was used in one existing environment; a clean install from `manta.yml` was not tested.

### 4. Shape prior: common outer shape learned from the specimens (`learn_shape_prior`)

New module `src/manta/reconstruction/_shape.py`, exported from `manta.reconstruction`: `learn_shape_prior`,
`ShapePrior`, `ShellFit`, `ShapePriorWarning`; option `shape_prior=` of `align_series`. Described in
`docs/development/3D_reconstruction.md` (section "Shape prior").

**Why.** Specimens that have the same outer shape in reality (e.g. embryos inside the egg shell) differ in their
reconstructions only for technical reasons (section compression, stacking shear, missing end sections). A common
shape learned from all specimens, with every specimen mapped onto it, removes these differences and makes the
specimens directly comparable (e.g. for videos and for non-rigid alignment between specimens).

**How it works.**
- `ShellFit.fit(points)`: the outer surface of one specimen in the prior frame (axis 0 = long axis): centre line
  per slab, one half-extent per axis, surface radius along 600 directions (97th percentile within 14 deg, smoothed
  22 deg, holes filled from the neighbourhood), plus a finer per-slab x angle pass. `to_ball` maps points into the
  unit ball (surface = unit sphere, relative depth kept). Direction statistics are computed in chunks (memory
  O(points x directions in the cap)); at most `max_points` (200,000) points are used for the fit.
- `learn_shape_prior(specimens, frame='pca'|'given'|array, mirror_axis=None, ...)`: the prior is the median of the
  specimens' physical surfaces (and their mirror images across `mirror_axis`), smoothed 12 deg. `ShapePrior.map`
  maps points of a specimen onto the prior (`x -> |b| P(b / |b|)`); `fit_points=` fits a new specimen's surface on
  other points (e.g. its cells when mapping its RNA molecules). `save` / `load` (.npz with all fits).
- Checks, each a `ShapePriorWarning` (nothing is dropped): a specimen does not fit when its shape differs from the
  prior after removing size and per-axis stretch (90th percentile of the relative radius difference > `shape_tol`
  0.10), when it is stretched more than `max_stretch` (1.5x) along an axis, or when more than `max_holes` (20 %) of
  its directions lack points; new specimens are checked when mapped; the specimens do not share one shape when more
  than 25 % do not fit or the median pairwise difference exceeds `pair_tol` (sqrt(2) x `shape_tol`); the prior is
  not stable when there are fewer than 5 specimens or the bootstrap spread (p95 over directions, 200 resamples) or
  the largest leave-one-out change of the prior radius exceeds `stability_tol` (5 %).
- Plot (`ShapePrior.plot`): drawn by default (`plot=True`), saved when `plot_path` is given: outlines of the prior,
  the specimens and bootstrap priors in three planes; shape difference and size per specimen; the verdicts.

**Maturity: prototype - needs more work.** Ported from a prototype on the development dataset (25 embryos, 2-22 h:
prior 451 x 187 x 183 um, bootstrap spread 3.9 %, leave-one-out 0.6 %, 19 / 25 embryos fit; the misfits are the
partial early reconstructions and two later embryos at 11-13 %). Synthetic tests (ellipsoids with technical
compression and missing ends, a pear-shaped specimen, a two-shape mixture, too few specimens, save / load,
3 million points) give the expected warnings: `tests/test_shape_prior.py` (10 tests; `pytest`, or run it with
`python`; pytest is not a declared dependency yet). Open points: the
tolerances are first guesses (calibrate on more datasets); the surface must be star-shaped around the centre line
(not for strongly curved or branched shapes); the map is radial only (it does not match internal structures);
mapping speed is ~10 us per point on the CPU (no GPU path).
