"""Shift metrics: identity, ordering, and insensitivity to point count.

These three properties are what the README claims, so they are what the tests
check. All data is synthetic.
"""

import numpy as np
import pytest

from pcc_corpus_probe.occupancy_stats import cloud_profile, corpus_profile
from pcc_corpus_probe.pcio import CorpusError
from pcc_corpus_probe.shift import (
    MIN_PARENTS_FOR_PEAK,
    corpus_shift,
    level_cohens_d,
    level_wasserstein,
)
from pcc_corpus_probe.synthetic import generate, make_corpus

DEPTH = 7


def _profile(kind, n_points=120_000, seed=0, depth=DEPTH, label=""):
    return cloud_profile(generate(kind, n_points=n_points, seed=seed),
                         depth=depth, label=label or kind)


# --------------------------------------------------------------------------
# the metrics themselves
# --------------------------------------------------------------------------

def test_wasserstein_of_a_distribution_with_itself_is_zero():
    pmf = np.array([0.1, 0.2, 0.05, 0.15, 0.2, 0.1, 0.1, 0.1])
    assert level_wasserstein(pmf, pmf) == pytest.approx(0.0, abs=1e-12)


def test_wasserstein_spans_the_support():
    """Moving all mass from 1 child to 8 costs exactly 7."""
    lo, hi = np.zeros(8), np.zeros(8)
    lo[0], hi[7] = 1.0, 1.0
    assert level_wasserstein(lo, hi) == pytest.approx(7.0, abs=1e-12)


def test_wasserstein_is_symmetric_and_non_negative():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(8))
        q = rng.dirichlet(np.ones(8))
        w = level_wasserstein(p, q)
        assert w >= 0.0
        assert w == pytest.approx(level_wasserstein(q, p), abs=1e-12)


def test_wasserstein_obeys_the_triangle_inequality():
    """It is a metric, so a detour is never cheaper than going direct."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        p, q, r = (rng.dirichlet(np.ones(8)) for _ in range(3))
        assert level_wasserstein(p, r) <= (
            level_wasserstein(p, q) + level_wasserstein(q, r) + 1e-12
        )


def test_cohens_d_signs_and_edge_cases():
    assert level_cohens_d(5.0, 1.0, 100, 4.0, 1.0, 100) == pytest.approx(1.0)
    assert level_cohens_d(4.0, 1.0, 100, 5.0, 1.0, 100) == pytest.approx(-1.0)
    assert level_cohens_d(4.0, 0.0, 100, 4.0, 0.0, 100) == 0.0
    # Zero variance in both corpora but different means: unbounded effect size,
    # reported as such rather than as a large finite number.
    assert level_cohens_d(5.0, 0.0, 100, 4.0, 0.0, 100) == np.inf
    assert np.isnan(level_cohens_d(np.nan, 1.0, 10, 4.0, 1.0, 10))


# --------------------------------------------------------------------------
# corpus against itself
# --------------------------------------------------------------------------

def test_a_corpus_against_itself_has_zero_shift():
    """The property the tool would be useless without."""
    prof = _profile("sphere", seed=20)
    report = corpus_shift(prof, prof)
    np.testing.assert_allclose(report.wasserstein, 0.0, atol=1e-12)
    np.testing.assert_allclose(report.cohens_d, 0.0, atol=1e-12)
    assert report.mean_wasserstein == pytest.approx(0.0, abs=1e-12)
    assert report.peak_wasserstein == pytest.approx(0.0, abs=1e-12)


def test_shift_is_symmetric_in_wasserstein_and_antisymmetric_in_d():
    a, b = _profile("sphere", seed=21), _profile("lidar", seed=21)
    ab, ba = corpus_shift(a, b), corpus_shift(b, a)
    np.testing.assert_allclose(ab.wasserstein, ba.wasserstein, atol=1e-12)
    np.testing.assert_allclose(ab.cohens_d, -ba.cohens_d, atol=1e-12)


def test_comparing_different_depths_raises():
    a = _profile("sphere", seed=22, depth=6)
    b = _profile("sphere", seed=22, depth=7)
    with pytest.raises(CorpusError):
        corpus_shift(a, b)


# --------------------------------------------------------------------------
# the ordering that makes the probe useful
# --------------------------------------------------------------------------

def test_dense_vs_sparse_shift_dominates_dense_vs_dense():
    """The headline claim: unlike corpora separate from like corpora.

    Two independently seeded draws of the same generator differ only by
    sampling noise. A solid and a set of scan lines differ structurally. The
    second gap must be far larger than the first, or the metric could not be
    used to screen a training corpus.
    """
    dense_a = _profile("cube", seed=30)
    dense_b = _profile("cube", seed=31)
    sparse = _profile("lidar", seed=32)

    like = corpus_shift(dense_a, dense_b).mean_wasserstein
    unlike = corpus_shift(dense_a, sparse).mean_wasserstein

    assert like < 0.05, f"two draws of the same generator should barely differ, got {like}"
    assert unlike > 20 * like, f"like={like}, unlike={unlike}"


def test_surface_sits_between_solid_and_scan_lines():
    """A 2-manifold is nearer a solid than scan lines are."""
    cube = _profile("cube", seed=33)
    sphere = _profile("sphere", seed=34)
    lidar = _profile("lidar", seed=35)
    assert (corpus_shift(cube, sphere).mean_wasserstein
            < corpus_shift(cube, lidar).mean_wasserstein)


def test_two_tilted_planes_are_nearer_each_other_than_either_is_to_scan_lines():
    """Orientation matters less than intrinsic dimension.

    Both planes are 2-manifolds and differ only in how they cut the voxel grid,
    so the shift between them must stay well below the shift to a set of scan
    lines. Neither plane is axis aligned: an axis-aligned plane is a degenerate
    case whose child count is exactly 4 with zero spread, which would make this
    a comparison against a point mass rather than against a distribution.
    """
    a = cloud_profile(generate("plane", n_points=150_000, seed=36, tilt=0.35), depth=DEPTH)
    b = cloud_profile(generate("plane", n_points=150_000, seed=37, tilt=0.6), depth=DEPTH)
    lidar = _profile("lidar", seed=36)
    assert (corpus_shift(a, b).mean_wasserstein
            < corpus_shift(a, lidar).mean_wasserstein)


def test_an_axis_aligned_plane_is_a_point_mass_the_metric_can_see():
    """The distribution's shape, not just its mean, drives the shift.

    A flat plane and a tilted one have almost the same mean child count, so a
    metric built on means alone would call them identical. The Wasserstein
    distance between a point mass at 4 and a spread distribution with the same
    mean is not zero, which is the whole reason it is the reported metric.
    """
    flat = cloud_profile(generate("plane", n_points=150_000, seed=38), depth=DEPTH)
    tilted = cloud_profile(
        generate("plane", n_points=150_000, seed=38, tilt=0.6), depth=DEPTH)
    report = corpus_shift(flat, tilted)

    # Means agree closely at the fine levels...
    assert abs(report.density_a[-1] - report.density_b[-1]) < 0.5
    # ...but the shapes do not, and the metric reports that.
    assert report.wasserstein[-1] > 0.3
    # The flat plane is a point mass at 4 up to a handful of parents on the
    # patch boundary; the tilted one has genuine spread.
    assert flat.density_std[-1] < 0.05
    assert tilted.density_std[-1] > 0.5


# --------------------------------------------------------------------------
# the peak level must be supported by evidence
# --------------------------------------------------------------------------

def test_peak_level_ignores_levels_with_too_few_parents():
    """A near-empty coarse level must not be nominated as the peak.

    The top levels of an octree hold a handful of parents, so their child-count
    distributions are near point masses and can post a large distance on almost
    no evidence. Here level 2 does exactly that -- it has the largest raw
    distance of any level -- and the reported peak must be somewhere else.
    """
    a = _profile("sphere", n_points=400_000, seed=80)
    b = _profile("lidar", n_points=400_000, seed=80)
    report = corpus_shift(a, b)

    raw_peak_index = int(np.nanargmax(report.wasserstein))
    assert report.parents_a[raw_peak_index] < MIN_PARENTS_FOR_PEAK or \
        report.parents_b[raw_peak_index] < MIN_PARENTS_FOR_PEAK, \
        "fixture no longer exercises the guard; the raw peak is well supported"

    peak_index = int(np.where(report.levels == report.peak_level)[0][0])
    assert report.parents_a[peak_index] >= MIN_PARENTS_FOR_PEAK
    assert report.parents_b[peak_index] >= MIN_PARENTS_FOR_PEAK
    assert report.peak_wasserstein == report.wasserstein[peak_index]


def test_peak_falls_back_when_no_level_is_well_supported():
    """A tiny corpus has no level clearing the bar; the peak is still defined."""
    a = cloud_profile(generate("sphere", n_points=200, seed=81), depth=2)
    b = cloud_profile(generate("lidar", n_points=200, seed=81), depth=2)
    report = corpus_shift(a, b)
    assert report.parents_a.max() < MIN_PARENTS_FOR_PEAK
    assert report.peak_level in set(report.levels.tolist())
    assert not np.isnan(report.peak_wasserstein)


# --------------------------------------------------------------------------
# insensitivity to point count
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["sphere", "plane"])
def test_shift_is_insensitive_to_how_densely_the_surface_was_sampled(kind):
    """Oversampling the same surface must not register as a corpus shift.

    Once the voxel grid is saturated, extra points fall into voxels that are
    already occupied. A metric that moved with the raw point count would be
    measuring file size, not corpus structure.
    """
    few = cloud_profile(generate(kind, n_points=150_000, seed=40), depth=6)
    many = cloud_profile(generate(kind, n_points=600_000, seed=41), depth=6)
    lidar = cloud_profile(generate("lidar", n_points=150_000, seed=42), depth=6)

    by_sampling = corpus_shift(few, many).mean_wasserstein
    by_structure = corpus_shift(few, lidar).mean_wasserstein
    assert by_sampling < 0.15, f"4x the points moved the metric by {by_sampling}"
    assert by_structure > 10 * by_sampling


def test_shift_is_insensitive_to_the_number_of_clouds(tmp_path):
    """Two corpora drawn from one generator match, whatever their file counts."""
    small = make_corpus(tmp_path / "small", "sphere", n_clouds=2, n_points=80_000, seed=50)
    large = make_corpus(tmp_path / "large", "sphere", n_clouds=8, n_points=80_000, seed=60)
    report = corpus_shift(corpus_profile(small, depth=6), corpus_profile(large, depth=6))
    assert report.mean_wasserstein < 0.05


def test_duplicated_points_change_nothing_exactly():
    """Exact invariance, not approximate: voxelisation deduplicates first."""
    pts = generate("sphere", n_points=50_000, seed=70)
    once = cloud_profile(pts, depth=6)
    twice = cloud_profile(np.repeat(pts, 3, axis=0), depth=6)
    np.testing.assert_array_equal(once.occupied, twice.occupied)
    np.testing.assert_array_equal(once.child_hist, twice.child_hist)
    assert corpus_shift(once, twice).mean_wasserstein == pytest.approx(0.0, abs=1e-12)
