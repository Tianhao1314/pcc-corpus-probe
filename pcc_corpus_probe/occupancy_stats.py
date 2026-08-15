"""Multiscale occupancy statistics for a point cloud corpus.

Definition
----------
Every point cloud is voxelised into a cubic grid of side ``2**depth`` spanning
its own axis-aligned bounding box, which is the same construction an octree
based codec performs before it starts coding. Voxel coordinates are then
halved repeatedly, giving levels ``depth`` (finest) down to ``0`` (one root
voxel). A voxel is *occupied* if at least one point falls inside it.

For every level ``l`` in ``1..depth`` the probe records the **occupancy
density**

    d(l) = (number of occupied voxels at level l)
           / (number of occupied voxels at level l-1)

i.e. **the mean number of occupied children per occupied parent**, a number in
``(1, 8]``. It is the quantity a multiscale representation is implicitly
conditioned on: ``d(l)`` near 8 means a parent's eight children are almost
always all occupied and the level carries little information, ``d(l)`` near 1
means the surface is locally thin and each level roughly reproduces its
parent.

The full per-parent child-count distribution -- how many parents have 1, 2,
... 8 occupied children -- is kept as well, because two corpora can share a
mean and differ sharply in shape, and it is the shape that the shift metrics
in :mod:`pcc_corpus_probe.shift` compare.

Normalisation, stated explicitly
--------------------------------
The bounding box is **per cloud and cubic** (centred, side = the largest of the
three extents). Two consequences worth being clear about:

* the statistics are invariant to the units and to the overall size of a
  cloud, so a lidar sweep spanning 100 m and a human body spanning 2 m are
  compared at the same *relative* scale rather than the same absolute voxel
  size;
* they therefore describe the **shape of the occupancy pattern**, not absolute
  point density in points per cubic metre. If absolute density is what you
  want, pass an explicit shared ``bbox``.

Oversampling a surface does not change the numbers once the voxel grid is
saturated, which is what makes these statistics comparable across corpora
recorded with different sensors and different point counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .pcio import CorpusError, iter_corpus, read_cloud

__all__ = [
    "MAX_CHILDREN",
    "ScaleProfile",
    "cubic_bbox",
    "voxelise",
    "cloud_profile",
    "corpus_profile",
]

MAX_CHILDREN = 8
_MAX_DEPTH = 16


@dataclass(frozen=True)
class ScaleProfile:
    """Multiscale occupancy statistics, additive over clouds.

    Attributes
    ----------
    depth:
        Number of octree levels below the root.
    occupied:
        Length ``depth + 1``. ``occupied[l]`` is the total number of occupied
        voxels at level ``l``, summed over every cloud in the corpus.
        ``occupied[0]`` equals the number of clouds (one root each).
    child_hist:
        Shape ``(depth, 8)`` integer array. ``child_hist[l - 1, k - 1]`` counts
        the occupied parents at level ``l - 1`` that have exactly ``k``
        occupied children at level ``l``.
    n_clouds, n_points:
        Corpus size, carried along for reporting.
    label:
        Human readable corpus name, used by the report.
    """

    depth: int
    occupied: np.ndarray
    child_hist: np.ndarray
    n_clouds: int
    n_points: int
    label: str = ""
    per_cloud: tuple = field(default=(), repr=False)

    # -- derived quantities -------------------------------------------------

    @property
    def levels(self) -> np.ndarray:
        """Levels ``1..depth`` for which an occupancy density is defined."""
        return np.arange(1, self.depth + 1)

    @property
    def density(self) -> np.ndarray:
        """Mean occupied children per occupied parent, one entry per level."""
        parents = self.occupied[:-1].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(parents > 0, self.occupied[1:] / parents, np.nan)
        return out

    @property
    def density_pmf(self) -> np.ndarray:
        """Row-normalised child-count distribution, shape ``(depth, 8)``."""
        totals = self.child_hist.sum(axis=1, keepdims=True).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(totals > 0, self.child_hist / totals, np.nan)

    @property
    def density_std(self) -> np.ndarray:
        """Per-level standard deviation of the per-parent child count."""
        pmf = self.density_pmf
        k = np.arange(1, MAX_CHILDREN + 1, dtype=float)
        mean = (pmf * k).sum(axis=1)
        var = (pmf * (k - mean[:, None]) ** 2).sum(axis=1)
        return np.sqrt(var)

    @property
    def sparsity(self) -> np.ndarray:
        """Occupied fraction of the full grid at each level ``0..depth``."""
        cells = self.n_clouds * (8.0 ** np.arange(self.depth + 1))
        return self.occupied / cells

    @property
    def saturation(self) -> float:
        """Mean points per occupied voxel at the finest level.

        The number to check before trusting anything else in the profile. As it
        approaches 1, the voxel grid is finer than the point sampling, every
        point gets a voxel to itself, and the occupancy density falls towards 1
        no matter what the underlying geometry is. At that point the profile is
        measuring **how densely the cloud was sampled**, not how it is
        structured. Reduce ``depth`` until this is comfortably above 1.
        """
        finest = self.occupied[-1]
        return float(self.n_points / finest) if finest else float("nan")

    def undersampled(self, threshold: float = 2.0) -> bool:
        """True when :attr:`saturation` is too low for the profile to mean much."""
        sat = self.saturation
        return bool(np.isnan(sat) or sat < threshold)

    def n_parents(self) -> np.ndarray:
        """Number of occupied parents contributing to each level ``1..depth``."""
        return self.child_hist.sum(axis=1)

    # -- combination --------------------------------------------------------

    def __add__(self, other: "ScaleProfile") -> "ScaleProfile":
        if not isinstance(other, ScaleProfile):
            return NotImplemented
        if self.depth != other.depth:
            raise CorpusError(
                f"cannot combine profiles of different depth ({self.depth} vs {other.depth})"
            )
        return ScaleProfile(
            depth=self.depth,
            occupied=self.occupied + other.occupied,
            child_hist=self.child_hist + other.child_hist,
            n_clouds=self.n_clouds + other.n_clouds,
            n_points=self.n_points + other.n_points,
            label=self.label or other.label,
            per_cloud=self.per_cloud + other.per_cloud,
        )

    def relabel(self, label: str) -> "ScaleProfile":
        return replace(self, label=label)

    def as_dict(self) -> dict:
        """Plain-Python view, for JSON output."""
        return {
            "label": self.label,
            "depth": self.depth,
            "n_clouds": self.n_clouds,
            "n_points": self.n_points,
            "saturation": self.saturation,
            "occupied": self.occupied.tolist(),
            "density": [None if np.isnan(v) else float(v) for v in self.density],
            "density_std": [None if np.isnan(v) else float(v) for v in self.density_std],
            "sparsity": self.sparsity.tolist(),
            "child_hist": self.child_hist.tolist(),
        }


# --------------------------------------------------------------------------
# voxelisation
# --------------------------------------------------------------------------

def cubic_bbox(points) -> tuple[np.ndarray, float]:
    """Return ``(origin, side)`` of the centred cube enclosing ``points``."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        raise CorpusError("cannot compute a bounding box of an empty point cloud")
    lo, hi = points.min(axis=0), points.max(axis=0)
    side = float((hi - lo).max())
    if side <= 0:  # a single point, or all points coincident
        side = 1.0
    centre = (lo + hi) / 2.0
    return centre - side / 2.0, side


def voxelise(points, depth: int, bbox=None) -> np.ndarray:
    """Voxelise into a ``2**depth`` cubic grid; return unique ``int64`` coords.

    ``bbox`` is either ``None`` (use the cloud's own cubic bounding box) or an
    ``(origin, side)`` pair, which lets several clouds share one grid.

    >>> pts = [[0, 0, 0], [1, 1, 1], [0.9, 0.9, 0.9]]
    >>> voxelise(pts, depth=1).tolist()          # two corners of the unit cube
    [[0, 0, 0], [1, 1, 1]]
    """
    if not isinstance(depth, (int, np.integer)) or not 1 <= depth <= _MAX_DEPTH:
        raise CorpusError(f"depth must be an integer in 1..{_MAX_DEPTH}, got {depth!r}")
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.int64)

    origin, side = cubic_bbox(points) if bbox is None else bbox
    grid = 1 << depth
    coords = np.floor((points - np.asarray(origin, dtype=float)) / float(side) * grid)
    coords = np.clip(coords, 0, grid - 1).astype(np.int64)
    return _unique_coords(coords)


def _pack(coords: np.ndarray, bits: int) -> np.ndarray:
    """Pack (N, 3) non-negative coords below ``2**bits`` into one int64 key."""
    return (coords[:, 0] << (2 * bits)) | (coords[:, 1] << bits) | coords[:, 2]


def _bits_for(coords: np.ndarray) -> int:
    return max(1, int(coords.max())).bit_length()


def _group(coords: np.ndarray):
    """Group identical rows. Return ``(unique_rows, count_per_unique_row)``.

    One sort does both jobs: the distinct parents needed by the next level up
    and the child counts needed for this level's histogram.
    """
    keys = _pack(coords, _bits_for(coords))
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    counts = np.diff(np.concatenate((starts, [len(ordered)])))
    return np.ascontiguousarray(coords[order[starts]]), counts


def _unique_coords(coords: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        return coords
    return _group(coords)[0]


# --------------------------------------------------------------------------
# profiles
# --------------------------------------------------------------------------

def cloud_profile(points, depth: int = 8, bbox=None, label: str = "") -> ScaleProfile:
    """Multiscale occupancy statistics of a single point cloud."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    coords = voxelise(points, depth, bbox)

    occupied = np.zeros(depth + 1, dtype=np.int64)
    child_hist = np.zeros((depth, MAX_CHILDREN), dtype=np.int64)
    if len(coords) == 0:
        return ScaleProfile(depth, occupied, child_hist, 0, 0, label)

    occupied[depth] = len(coords)
    level = coords
    for l in range(depth, 0, -1):
        # ``level`` holds distinct occupied voxels, so grouping their parents
        # counts occupied children per parent directly. A parent has at most
        # eight children, so the counts land in 1..8 by construction.
        parents, counts = _group(level >> 1)
        child_hist[l - 1] = np.bincount(counts, minlength=MAX_CHILDREN + 1)[1:MAX_CHILDREN + 1]
        occupied[l - 1] = len(parents)
        level = parents

    return ScaleProfile(
        depth=depth,
        occupied=occupied,
        child_hist=child_hist,
        n_clouds=1,
        n_points=len(points),
        label=label,
        per_cloud=((label, int(len(points)), int(occupied[depth])),),
    )


def corpus_profile(directory, depth: int = 8, bbox=None, label: str | None = None,
                   limit: int | None = None, recursive: bool = True) -> ScaleProfile:
    """Pooled multiscale occupancy statistics of every cloud in a directory.

    Pooling is a plain sum of the per-cloud occupied-voxel counts and
    child-count histograms, so a corpus is weighted by the number of voxels it
    contributes rather than by the number of files -- a corpus of one large
    cloud and a corpus of a hundred small ones are on the same footing.
    """
    directory = Path(directory)
    total = None
    for i, (name, points) in enumerate(iter_corpus(directory, recursive)):
        if limit is not None and i >= limit:
            break
        one = cloud_profile(points, depth, bbox, label=name)
        total = one if total is None else total + one
    if total is None:
        raise CorpusError(f"{directory} yielded no readable point clouds")
    return total.relabel(label if label is not None else directory.name)


def file_profile(path, depth: int = 8, bbox=None) -> ScaleProfile:
    """Convenience wrapper: profile of one point cloud file on disk."""
    path = Path(path)
    return cloud_profile(read_cloud(path), depth, bbox, label=path.name)
