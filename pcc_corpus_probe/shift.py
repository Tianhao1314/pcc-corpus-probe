"""Distribution shift between two point cloud corpora.

Two established metrics are reported per octree level, both computed on the
per-parent occupied-child count described in
:mod:`pcc_corpus_probe.occupancy_stats`. Neither is invented here; both have a
standard definition and a standard interpretation.

``wasserstein``
    The 1-Wasserstein (earth mover's) distance between the two child-count
    distributions, in units of **occupied children**. It answers "on average,
    how far does a parent's child count have to move to turn corpus A's
    distribution into corpus B's". It is 0 for identical distributions, and
    bounded above by 7 (the width of the 1..8 support). Unlike a KL
    divergence it stays finite when one distribution has empty bins, which
    happens routinely at coarse levels, and unlike a difference of means it
    notices a change of shape at a fixed mean.

``cohens_d``
    The standardised mean difference of the same quantity: the difference in
    mean occupied children divided by the pooled standard deviation. Signed --
    positive means corpus A is the denser of the two at that level -- and read
    with the usual convention that |d| around 0.2 is small, 0.5 medium and
    0.8 large.

Reading the result
------------------
The per-level curve matters more than the headline number. A shift
concentrated at fine levels means the two corpora differ in surface sampling
density; a shift that persists into coarse levels means they differ in overall
geometry and occupancy structure, which is the harder kind of difference to
train through.

References
----------
* L. V. Kantorovich, *On the translocation of masses*, 1942 -- the transport
  distance used here as ``wasserstein``.
* J. Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed.,
  1988 -- the standardised mean difference used here as ``cohens_d``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance

from .occupancy_stats import MAX_CHILDREN, ScaleProfile
from .pcio import CorpusError

__all__ = [
    "MIN_PARENTS_FOR_PEAK",
    "ShiftReport",
    "corpus_shift",
    "level_wasserstein",
    "level_cohens_d",
]

_SUPPORT = np.arange(1, MAX_CHILDREN + 1, dtype=float)

#: Levels with fewer occupied parents than this are not eligible to be reported
#: as the peak of the shift; see :attr:`ShiftReport.peak_level`.
MIN_PARENTS_FOR_PEAK = 100


@dataclass(frozen=True)
class ShiftReport:
    """Per-level distribution shift between two :class:`ScaleProfile` objects."""

    a_label: str
    b_label: str
    levels: np.ndarray
    wasserstein: np.ndarray
    cohens_d: np.ndarray
    density_a: np.ndarray
    density_b: np.ndarray
    parents_a: np.ndarray
    parents_b: np.ndarray

    @property
    def mean_wasserstein(self) -> float:
        """Unweighted mean over levels -- the headline shift number."""
        return float(np.nanmean(self.wasserstein))

    @property
    def weighted_wasserstein(self) -> float:
        """Mean over levels weighted by how many parents each level contains.

        Fine levels hold almost all the parents, so this number is dominated by
        surface sampling density. Report it alongside, never instead of,
        :attr:`mean_wasserstein`.
        """
        w = (self.parents_a + self.parents_b).astype(float)
        if w.sum() <= 0:
            return float("nan")
        return float(np.nansum(self.wasserstein * w) / w.sum())

    @property
    def peak_level(self) -> int:
        """The level at which the two corpora disagree most.

        Restricted to levels where **both** corpora have at least
        ``MIN_PARENTS_FOR_PEAK`` occupied parents. The top two or three levels
        of an octree contain a handful of parents each, so their child-count
        distributions are near point masses and can post a large distance on
        almost no evidence -- reporting one of those as "where the corpora
        differ" would be an artefact of the octree, not a finding. If no level
        clears the bar, every level is considered and the answer is as noisy as
        the data allows.
        """
        w = np.asarray(self.wasserstein, dtype=float)
        if np.all(np.isnan(w)):
            return -1
        enough = (self.parents_a >= MIN_PARENTS_FOR_PEAK) & \
                 (self.parents_b >= MIN_PARENTS_FOR_PEAK)
        candidates = np.where(enough & ~np.isnan(w), w, -np.inf)
        if not np.any(np.isfinite(candidates)):
            candidates = np.where(np.isnan(w), -np.inf, w)
        return int(self.levels[int(np.argmax(candidates))])

    @property
    def peak_wasserstein(self) -> float:
        """The distance at :attr:`peak_level`.

        Not necessarily the largest entry of :attr:`wasserstein`: a coarse
        level with too few parents to be trusted can post a larger number and
        is deliberately excluded. Read the two together or neither.
        """
        peak = self.peak_level
        if peak < 0:
            return float("nan")
        return float(self.wasserstein[int(np.where(self.levels == peak)[0][0])])

    def as_dict(self) -> dict:
        def clean(arr):
            return [None if np.isnan(v) else float(v) for v in arr]

        return {
            "a": self.a_label,
            "b": self.b_label,
            "levels": self.levels.tolist(),
            "wasserstein": clean(self.wasserstein),
            "cohens_d": clean(self.cohens_d),
            "density_a": clean(self.density_a),
            "density_b": clean(self.density_b),
            "mean_wasserstein": self.mean_wasserstein,
            "weighted_wasserstein": self.weighted_wasserstein,
            "peak_wasserstein": self.peak_wasserstein,
            "peak_level": self.peak_level,
        }


def level_wasserstein(pmf_a, pmf_b) -> float:
    """1-Wasserstein distance between two child-count distributions.

    >>> import numpy as np
    >>> p = np.zeros(8); p[0] = 1.0            # every parent has 1 child
    >>> q = np.zeros(8); q[7] = 1.0            # every parent has 8
    >>> round(level_wasserstein(p, p), 12)
    0.0
    >>> round(level_wasserstein(p, q), 12)     # the full width of the support
    7.0
    """
    pmf_a = np.asarray(pmf_a, dtype=float)
    pmf_b = np.asarray(pmf_b, dtype=float)
    if np.any(np.isnan(pmf_a)) or np.any(np.isnan(pmf_b)):
        return float("nan")
    if pmf_a.sum() <= 0 or pmf_b.sum() <= 0:
        return float("nan")
    return float(wasserstein_distance(_SUPPORT, _SUPPORT, pmf_a, pmf_b))


def level_cohens_d(mean_a, std_a, n_a, mean_b, std_b, n_b) -> float:
    """Standardised mean difference of A relative to B.

    Returns ``+/-inf`` when both corpora have zero variance at this level but
    different means -- an effect size that is genuinely unbounded, rather than
    a large finite number that would invite over-reading.
    """
    if min(n_a, n_b) < 1 or np.isnan(mean_a) or np.isnan(mean_b):
        return float("nan")
    if n_a + n_b <= 2:
        pooled = float(np.sqrt((std_a ** 2 + std_b ** 2) / 2.0))
    else:
        pooled = float(np.sqrt(
            ((n_a - 1) * std_a ** 2 + (n_b - 1) * std_b ** 2) / (n_a + n_b - 2)
        ))
    diff = float(mean_a - mean_b)
    if pooled == 0.0:
        return 0.0 if diff == 0.0 else float(np.sign(diff) * np.inf)
    return diff / pooled


def corpus_shift(a: ScaleProfile, b: ScaleProfile) -> ShiftReport:
    """Compare two corpus profiles level by level.

    The two profiles must have been built at the same ``depth``; comparing
    different depths would silently compare different physical scales.
    """
    if not isinstance(a, ScaleProfile) or not isinstance(b, ScaleProfile):
        raise CorpusError("corpus_shift expects two ScaleProfile objects")
    if a.depth != b.depth:
        raise CorpusError(
            f"cannot compare profiles built at different depths "
            f"({a.label or 'A'}: {a.depth}, {b.label or 'B'}: {b.depth}) -- "
            "rebuild both at the same depth"
        )

    pmf_a, pmf_b = a.density_pmf, b.density_pmf
    mean_a, mean_b = a.density, b.density
    std_a, std_b = a.density_std, b.density_std
    n_a, n_b = a.n_parents(), b.n_parents()

    w = np.array([level_wasserstein(pmf_a[i], pmf_b[i]) for i in range(a.depth)])
    d = np.array([
        level_cohens_d(mean_a[i], std_a[i], n_a[i], mean_b[i], std_b[i], n_b[i])
        for i in range(a.depth)
    ])

    return ShiftReport(
        a_label=a.label or "A",
        b_label=b.label or "B",
        levels=a.levels,
        wasserstein=w,
        cohens_d=d,
        density_a=mean_a,
        density_b=mean_b,
        parents_a=n_a,
        parents_b=n_b,
    )
