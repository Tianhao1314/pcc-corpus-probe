"""Occupancy statistics: the cases whose answers are known in closed form.

Every fixture here is synthetic. The probe's job is to report the occupancy
structure of a corpus, so the tests build corpora whose occupancy structure is
known by construction and check the probe agrees.
"""

import numpy as np
import pytest

from pcc_corpus_probe.occupancy_stats import (
    MAX_CHILDREN,
    cloud_profile,
    corpus_profile,
    cubic_bbox,
    voxelise,
)
from pcc_corpus_probe.pcio import CorpusError
from pcc_corpus_probe.synthetic import generate, make_corpus


# --------------------------------------------------------------------------
# voxelisation
# --------------------------------------------------------------------------

def test_voxelise_deduplicates():
    """Repeating a point cannot change the occupancy pattern."""
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    once = voxelise(pts, depth=3)
    tenfold = voxelise(np.repeat(pts, 10, axis=0), depth=3)
    assert len(once) == 2
    np.testing.assert_array_equal(np.sort(once, axis=0), np.sort(tenfold, axis=0))


def test_voxelise_is_translation_and_scale_invariant():
    """The per-cloud cubic bounding box removes the choice of world units."""
    pts = generate("sphere", n_points=20_000, seed=1)
    base = voxelise(pts, depth=6)
    moved = voxelise(pts * 37.0 + np.array([1e3, -5.0, 42.0]), depth=6)
    np.testing.assert_array_equal(np.sort(base, axis=0), np.sort(moved, axis=0))


def test_voxelise_stays_inside_the_grid():
    pts = generate("cube", n_points=5_000, seed=2)
    coords = voxelise(pts, depth=5)
    assert coords.min() >= 0
    assert coords.max() <= (1 << 5) - 1


def test_cubic_bbox_of_a_degenerate_cloud():
    """A planar or single-point cloud still gets a non-degenerate cube."""
    origin, side = cubic_bbox(np.zeros((4, 3)))
    assert side == 1.0
    assert np.all(np.isfinite(origin))


@pytest.mark.parametrize("depth", [0, -1, 17, 2.5, "8"])
def test_voxelise_rejects_bad_depth(depth):
    with pytest.raises(CorpusError):
        voxelise(np.zeros((4, 3)), depth=depth)


# --------------------------------------------------------------------------
# the profile's internal consistency
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["cube", "sphere", "plane", "lidar"])
def test_density_matches_the_occupied_voxel_ratio(kind):
    """The child histogram and the occupied-voxel counts must agree exactly.

    They are computed from the same grouping, so a discrepancy would mean the
    histogram had lost or double-counted parents.
    """
    prof = cloud_profile(generate(kind, n_points=40_000, seed=3), depth=7)
    ratio = prof.occupied[1:] / prof.occupied[:-1]
    np.testing.assert_allclose(prof.density, ratio, rtol=1e-12)
    np.testing.assert_array_equal(prof.n_parents(), prof.occupied[:-1])


@pytest.mark.parametrize("kind", ["cube", "sphere", "plane", "lidar"])
def test_density_is_bounded_by_the_octree(kind):
    """An occupied parent has at least one and at most eight occupied children."""
    prof = cloud_profile(generate(kind, n_points=40_000, seed=4), depth=7)
    assert np.all(prof.density > 1.0 - 1e-12)
    assert np.all(prof.density <= MAX_CHILDREN + 1e-12)
    assert prof.occupied[0] == 1               # exactly one root
    assert np.all(np.diff(prof.occupied) >= 0)  # finer levels are never coarser


def test_pmf_rows_sum_to_one():
    prof = cloud_profile(generate("sphere", n_points=30_000, seed=5), depth=6)
    np.testing.assert_allclose(prof.density_pmf.sum(axis=1), 1.0, atol=1e-12)


def test_profiles_add():
    """Pooling two corpora is a plain sum of counts."""
    a = cloud_profile(generate("sphere", n_points=10_000, seed=6), depth=5)
    b = cloud_profile(generate("sphere", n_points=10_000, seed=7), depth=5)
    both = a + b
    np.testing.assert_array_equal(both.occupied, a.occupied + b.occupied)
    np.testing.assert_array_equal(both.child_hist, a.child_hist + b.child_hist)
    assert both.n_clouds == 2
    assert both.n_points == a.n_points + b.n_points


def test_profiles_of_different_depth_refuse_to_combine():
    a = cloud_profile(generate("sphere", n_points=5_000, seed=8), depth=5)
    b = cloud_profile(generate("sphere", n_points=5_000, seed=8), depth=6)
    with pytest.raises(CorpusError):
        a + b


# --------------------------------------------------------------------------
# the ordering the probe exists to detect
# --------------------------------------------------------------------------

def test_generators_are_ordered_by_intrinsic_dimension():
    """Solid > surface > scan lines, at a level where all three are resolved.

    This is the property the whole package rests on: if the occupancy density
    did not separate a solid from a surface from a set of curves, it would not
    be measuring what the docstring claims it measures.

    The comparison is made at level 6, which is fine enough for the lidar rings
    to separate and -- given the point counts below -- still coarse enough for
    the solid to be fully sampled. Each generator is given enough points to
    saturate the grid at that level; see
    ``test_an_undersampled_solid_stops_looking_solid`` for what happens when
    that condition is not met.
    """
    depth = 6
    profiles = {
        "cube": cloud_profile(generate("cube", n_points=1_500_000, seed=9), depth=depth),
        "sphere": cloud_profile(generate("sphere", n_points=400_000, seed=9), depth=depth),
        "lidar": cloud_profile(generate("lidar", n_points=300_000, seed=9), depth=depth),
    }
    for kind, prof in profiles.items():
        assert not prof.undersampled(), f"{kind} is undersampled at depth {depth}"

    cube = profiles["cube"].density[depth - 1]
    sphere = profiles["sphere"].density[depth - 1]
    lidar = profiles["lidar"].density[depth - 1]
    assert cube > sphere > lidar, f"{cube=} {sphere=} {lidar=}"
    assert cube > 7.5      # a solid: nearly every parent fully occupied
    assert 3.0 < sphere < 5.0   # a 2-manifold cuts about half a parent's children
    assert lidar < 3.0     # 1-manifolds leave most children empty


def test_an_axis_aligned_plane_has_density_exactly_four():
    """A closed-form case: a plane on a grid boundary splits every parent 4/8.

    Exactly four of a parent's eight children lie on either side of an axis
    plane, so the answer is 4.000..., with no sampling noise at all. If this
    ever comes out otherwise, the octree indexing is wrong.

    Checked at depth 6, where the patch is sampled densely enough that not even
    its boundary voxels are ragged.
    """
    prof = cloud_profile(generate("plane", n_points=300_000, seed=10), depth=6)
    np.testing.assert_allclose(prof.density, 4.0, atol=1e-12)
    np.testing.assert_allclose(prof.density_std, 0.0, atol=1e-12)
    # Every occupied parent, at every level, has exactly four occupied children.
    assert prof.child_hist[:, 3].sum() == prof.child_hist.sum()


def test_an_undersampled_solid_stops_looking_solid():
    """The failure mode the saturation warning exists for.

    A solid sampled with too few points for the chosen depth reports a low
    occupancy density -- not because it is sparse, but because every point has
    a voxel to itself. The probe must flag this rather than report the number
    as if it described the geometry.
    """
    thin = cloud_profile(generate("cube", n_points=100_000, seed=11), depth=7)
    assert thin.undersampled()
    assert thin.saturation < 2.0
    assert thin.density[-1] < 2.0          # looks sparse, is not

    thick = cloud_profile(generate("cube", n_points=100_000, seed=11), depth=4)
    assert not thick.undersampled()
    assert thick.density[-1] > 7.5         # the same cloud, read at a sane depth


def test_scan_lines_are_sparse_once_the_rings_are_resolved():
    """A locally 1-D structure splits into a little over two children per parent."""
    prof = cloud_profile(generate("lidar", n_points=300_000, seed=12), depth=7)
    assert not prof.undersampled()
    assert 1.0 < prof.density[-1] < 3.0


# --------------------------------------------------------------------------
# corpus level
# --------------------------------------------------------------------------

def test_corpus_profile_pools_the_directory(tmp_path):
    d = make_corpus(tmp_path / "sphere", "sphere", n_clouds=3, n_points=8_000, seed=12)
    prof = corpus_profile(d, depth=6)
    assert prof.n_clouds == 3
    assert prof.n_points == 3 * 8_000
    assert prof.occupied[0] == 3          # one root per cloud
    assert prof.label == "sphere"


def test_corpus_profile_honours_limit(tmp_path):
    d = make_corpus(tmp_path / "c", "plane", n_clouds=5, n_points=4_000, seed=13)
    assert corpus_profile(d, depth=5, limit=2).n_clouds == 2


def test_corpus_profile_rejects_an_empty_directory(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(CorpusError):
        corpus_profile(tmp_path / "empty", depth=5)
