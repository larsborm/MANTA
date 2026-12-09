"""Tests of the shape prior (manta.reconstruction.learn_shape_prior) on synthetic specimens.

Run with pytest (`pytest tests/test_shape_prior.py`) or directly (`python tests/test_shape_prior.py`).
"""
import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")

from manta.reconstruction import ShapePrior, ShapePriorWarning, ShellFit, learn_shape_prior  # noqa: E402

AXES = (225.0, 93.0, 92.0)


def specimen(rng, n=8000, squash=1.0, size=1.0, cut=None, shape="ellipsoid"):
    """Points filling a body (denser near the surface), compressed by `squash` in axis 1 vs 2 (technical), optionally
    missing the end beyond cut x half-length; 'pear': one end much fatter (a different shape)."""
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.where(rng.random(n) < 0.4, rng.uniform(0.9, 1.0, n), rng.random(n) ** (1 / 3))
    a = np.array(AXES) * size
    P = u * r[:, None] * a
    if shape == "pear":
        P[:, 1:] *= 1 + 0.6 * (P[:, :1] / a[0])
    P[:, 1] *= squash
    P[:, 2] /= squash
    if cut is not None:
        P = P[P[:, 0] < cut * a[0]]
    return P + rng.normal(scale=2, size=P.shape) + rng.normal(scale=20, size=3)


def same_shape_set(seed=1, k=12):
    """k specimens of one shape with realistic technical differences: compression up to ~15 % between the two short
    axes, +-5 % size, every fourth missing the end beyond 0.8 half-length. (Much stronger compression with few
    specimens makes the prior's aspect ratio uncertain, and the prior is then rightly reported as not stable.)"""
    rng = np.random.default_rng(seed)
    return {f"s{i}": specimen(rng, squash=rng.uniform(0.87, 1.15), size=rng.uniform(0.95, 1.05),
                              cut=0.8 if i % 4 == 0 else None) for i in range(k)}


def learn(specimens, **kw):
    kw = {"frame": "given", "plot": False, "verbose": False, "n_boot": 50, **kw}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prior = learn_shape_prior(specimens, **kw)
    return prior, [str(x.message) for x in w if issubclass(x.category, ShapePriorWarning)]


def test_same_shape_is_stable_and_fits():
    prior, warns = learn(same_shape_set(), mirror_axis=2)
    assert warns == []
    assert prior.stability["stable"] and prior.stability["shared_shape"]
    assert prior.table["fits_prior"].all()
    # the technical compression is captured as stretch, not as shape difference
    assert prior.table[["stretch_1", "stretch_2"]].max().max() > 1.05
    assert (prior.table["deviation"] < 0.05).all()
    assert np.allclose(prior.extent, 2 * np.array(AXES), rtol=0.1)


def test_mapped_specimen_has_prior_shape():
    S = same_shape_set()
    prior, _ = learn(S)
    m, depth = prior.map(S["s3"], name="s3", return_depth=True)
    check = prior.check_fit(prior.fit_specimen(m, check=False), warn=False)
    assert check["fits_prior"] and check["deviation"] < 0.03
    assert all(abs(check[f"stretch_{a}"] - 1) < 0.05 for a in range(3))
    assert np.median(depth) < 1.0 and np.percentile(depth, 99) < 1.1


def test_different_shape_is_flagged():
    S = same_shape_set()
    S["pear"] = specimen(np.random.default_rng(7), shape="pear")
    prior, warns = learn(S)
    assert not prior.table.loc["pear", "fits_prior"]
    assert prior.table.drop("pear")["fits_prior"].all()
    assert any("pear" in w and "do not fit" in w for w in warns)


def test_new_specimen_is_checked_when_mapped():
    prior, _ = learn(same_shape_set())
    rng = np.random.default_rng(3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prior.map(specimen(rng), name="new ellipsoid")
    assert not [x for x in w if issubclass(x.category, ShapePriorWarning)]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prior.map(specimen(rng, shape="pear"), name="new pear")
    assert any("new pear" in str(x.message) for x in w if issubclass(x.category, ShapePriorWarning))


def test_mixture_of_shapes_is_not_one_shape():
    rng = np.random.default_rng(4)
    S = {f"e{i}": specimen(rng) for i in range(4)}
    S.update({f"p{i}": specimen(rng, shape="pear") for i in range(4)})
    prior, warns = learn(S)
    assert not prior.stability["shared_shape"]
    assert any("do not share one shape" in w for w in warns)


def test_too_few_specimens_is_not_stable():
    S = same_shape_set(k=3)
    prior, warns = learn(S)
    assert not prior.stability["stable"]
    assert any("not stable" in w for w in warns)


def test_pca_frame_recovers_long_axis():
    Q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    S = {k: v @ Q.T for k, v in same_shape_set().items()}
    prior, warns = learn(S, frame="pca")
    assert warns == []
    assert abs(prior.frame[0] @ Q[:, 0]) > 0.999
    assert np.isclose(np.linalg.det(prior.frame), 1.0)


def test_save_load_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path
    S = same_shape_set()
    prior, _ = learn(S)
    d = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp())
    prior.save(d / "prior.npz")
    loaded = ShapePrior.load(d / "prior.npz")
    assert np.array_equal(loaded.map(S["s1"], "s1"), prior.map(S["s1"], "s1"))
    assert loaded.stability == prior.stability
    assert list(loaded.table.columns) == list(prior.table.columns)


def test_plot_is_saved(tmp_path=None):
    import tempfile
    from pathlib import Path
    d = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp())
    learn(same_shape_set(), plot_path=d / "prior.png")
    assert (d / "prior.png").stat().st_size > 10_000


def test_input_validation():
    for bad in (np.zeros((10, 2)), np.zeros((50, 3))):
        try:
            learn_shape_prior({"a": bad, "b": bad}, plot=False, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    try:
        learn_shape_prior(same_shape_set(), frame=np.ones((3, 3)), plot=False, verbose=False)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a non-orthonormal frame")
    X = specimen(np.random.default_rng(2))
    X[:50] = np.nan
    ShellFit.fit(X)                                   # non-finite rows are ignored


if __name__ == "__main__":
    import sys
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} / {len(tests)} passed")
    sys.exit(1 if failed else 0)
