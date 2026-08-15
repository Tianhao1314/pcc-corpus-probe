# pcc-corpus-probe

Multiscale **occupancy** statistics for point cloud corpora, and a measure of
how far apart two corpora sit.

It answers one question, before you spend a week of GPU time on it:

> **Is this training corpus the same kind of data as the corpus I am going to
> be evaluated on?**

There is no codec in this repository, and no learned model. It looks only at
where the points are.

![occupancy density and distribution shift for two synthetic corpora](examples/surfaces_vs_scanlines.png)

## Install and run

```bash
git clone https://github.com/Tianhao1314/pcc-corpus-probe
cd pcc-corpus-probe
pip install -e .          # numpy, scipy, matplotlib
pytest -q                 # 61 tests
```

The package ships generators for synthetic point clouds, so the example below
runs end to end without downloading anything:

```bash
python -m pcc_corpus_probe synth demo/surfaces  --kind sphere --clouds 4 --points 200000
python -m pcc_corpus_probe synth demo/scanlines --kind lidar  --clouds 4 --points 200000
python -m pcc_corpus_probe report demo/surfaces demo/scanlines --depth 7 --outdir report
```

That writes `report/shift.png` (the figure above), `report/shift.md` and
`report/shift.json`, and prints a report that starts:

```
# Corpus shift report

| corpus | label | clouds | points | occupied voxels (finest) | points/voxel |
|---|---|---:|---:|---:|---:|
| A | `surfaces` | 4 | 800,000 | 234,093 | 3.42 |
| B | `scanlines` | 4 | 800,000 | 35,594 | 22.48 |

Octree depth 7; each cloud voxelised into its own cubic bounding box.

## Headline

- **mean 1-Wasserstein across levels: 1.353 children**
- parent-weighted mean: 1.556 children
- largest well-supported disagreement at **level 6**: 1.579 children
```

followed by the per-level table and a paragraph on how to read it.

Point it at your own data by replacing the two directories; `.ply` is read
natively, `.h5` needs `pip install 'pcc-corpus-probe[h5]'`.

```bash
python -m pcc_corpus_probe stats  DIR                 # one corpus
python -m pcc_corpus_probe shift  DIR_A DIR_B         # table only, no figure
python -m pcc_corpus_probe report DIR_A DIR_B         # figure + Markdown + JSON
```

## What it measures

Each cloud is voxelised into a cubic grid of side `2**depth` spanning its own
bounding box — the same construction an octree based codec performs before it
starts coding. Voxel coordinates are then halved repeatedly, giving levels
`depth` (finest) down to `0` (a single root voxel).

For every level `l` the probe records the **occupancy density**

```
d(l) = (occupied voxels at level l) / (occupied voxels at level l-1)
     = the mean number of occupied children per occupied parent,  in (1, 8]
```

This is the quantity a multiscale representation is implicitly conditioned on:

| `d(l)` | what the data looks like at that scale |
|---|---|
| near 8 | volumetric — a parent's eight children are nearly all occupied, and the level carries little new information |
| near 4 | a surface — a 2-manifold cuts roughly half of a parent's children |
| near 2 | curves — scan lines, wires, thin structure; most children of an occupied parent are empty |
| near 1 | isolated points — **or** a grid finer than your sampling; see the warning below |

The full per-parent child-count distribution is kept as well, not just its
mean, because two corpora can share a mean and differ sharply in shape.

### Normalisation, stated explicitly

The bounding box is **per cloud and cubic**. So the statistics are invariant to
units and to overall object size: a lidar sweep spanning 100 m and a human body
spanning 2 m are compared at the same *relative* scale. They describe the
**shape of the occupancy pattern**, not absolute density in points per cubic
metre. Pass an explicit shared bounding box if absolute density is what you
want.

Oversampling a surface does not move the numbers once the voxel grid is
saturated, which is what makes the statistics comparable across corpora
captured with different sensors at different point counts. There is a test for
exactly this.

### The one failure mode to know about

If a corpus has fewer than about two points per occupied voxel at the finest
level, the grid is finer than the sampling: every point gets a voxel to itself
and `d(l)` falls towards 1 **regardless of the geometry**. A densely sampled
solid and a sparse lidar sweep both report "sparse", for entirely different
reasons.

The probe reports points-per-voxel next to every corpus and prints a warning
when it drops below 2. If you see that warning, lower `--depth` and re-run.
This is not a subtle edge case — it is the first thing that goes wrong when
you point the tool at real data at the default depth.

## The two shift metrics

Both are computed per level on the child-count distribution. Neither is
invented here.

- **1-Wasserstein distance** (earth mover's), in units of *occupied children*.
  "On average, how far must a parent's child count move to turn corpus A's
  distribution into corpus B's." Zero for identical corpora, at most 7. It
  stays finite when a distribution has empty bins — routine at coarse levels,
  where a KL divergence would blow up — and unlike a difference of means it
  notices a change of shape at a fixed mean.
- **Cohen's _d_**, the standardised mean difference of the same quantity.
  Signed: positive means corpus A is the denser of the two at that level. Read
  with the usual convention that |d| ≈ 0.2 is small, 0.5 medium, 0.8 large.

The **per-level curve matters more than the headline number**. A shift confined
to fine levels means the corpora differ in surface sampling density. A shift
that persists into coarse levels means they differ in overall geometry, which
is the harder kind of difference to train through.

Two reported aggregates, because neither alone is honest: the unweighted mean
over levels treats every scale equally, while the parent-weighted mean is
dominated by the fine levels, where nearly all parents live. They can disagree,
and when they do that disagreement is the finding.

Coarse levels hold only a handful of parents, so their per-level distances rest
on very little evidence. Levels with fewer than 100 occupied parents are still
shown in the table but are not eligible to be reported as the peak.

## Where this came from

This is the corpus-statistics half of an attribution analysis from my master's
thesis on learned point cloud attribute compression. A model trained from
scratch underperformed the published result, and the question was why. The
conclusion was that the gap was attributable to **the density statistics of the
training corpus**, rather than to an implementation defect, the rate–distortion
weighting, the training schedule, or the capacity of the transform. The
evidence was a **rank reversal**: the model trained on our own corpus won on
that corpus and lost on the evaluation sequences. A related finding was that
the multiscale construction degrades markedly on sparse point clouds — a
cross-density generalisation boundary.

Being precise about what is and is not in this repository:

- **Here:** the corpus-side measurement — occupancy statistics and the shift
  between two corpora. It needs no codec and no trained model, which is why it
  can be released on its own.
- **Not here:** the thesis experiments themselves, the codec, any trained
  weights, and any dataset. Also not here is the other half of the analysis —
  a training-side probe that fine-tunes converged weights on a candidate corpus
  for a single epoch and measures how far the operating point is dragged. That
  one requires the codec, so it is not part of this release.

No thesis measurements are reproduced here, and the tool has not been validated
against a rate–distortion outcome. See the limitations below.

## Limitations

Stated plainly, because the tool is easy to over-read:

- **It measures occupancy structure, not compression performance.** It reports
  no bitrate, no distortion, and no BD-rate, and nothing in it is calibrated
  against any of those. A number from this tool is not a prediction of how a
  codec will perform.
- **It is a screening tool, not a predictive one.** A small shift is evidence
  that two corpora are structured alike; it is *not* evidence that a model
  trained on one will transfer to the other. It only rules out occupancy
  statistics as the reason it would not.
- **Geometry only.** Colour and reflectance are parsed and discarded. Two
  corpora with identical occupancy and wildly different attribute statistics
  are indistinguishable to this tool — which matters, given that attribute
  coding is what the thesis was about.
- **No calibration.** There is no threshold at which a shift becomes "too
  large". The metrics are interpretable in their own units and useful for
  ranking candidate corpora against one another; they do not come with a
  decision rule, and I have not established one.
- **The synthetic generators are idealised.** They separate cleanly by
  construction, which makes them good tests and weak evidence about real data.

## Tests

`pytest -q` runs 61 tests, all on synthetic data. They check the properties the
README claims rather than freezing snapshots:

- a densely sampled axis-aligned plane gives an occupancy density of **exactly
  4.000** at every level, with zero spread — a closed-form case that catches
  octree indexing bugs;
- the child histogram and the occupied-voxel counts agree exactly, and the
  density stays within `(1, 8]` for every generator;
- a corpus compared against itself gives exactly zero shift;
- the 1-Wasserstein distance is symmetric, non-negative, obeys the triangle
  inequality, and spans exactly 7 between the two extreme distributions;
- solid > surface > scan lines in occupancy density, at a level where all three
  are adequately sampled;
- an undersampled solid reports as sparse **and raises the saturation flag** —
  the failure mode above, pinned down by a test;
- shift between two draws of one generator stays below 0.05, while shift
  between unlike corpora is more than 20× larger;
- quadrupling the point count on the same surface moves the metric by less
  than 0.15, and duplicating points changes nothing *exactly*;
- a coarse level with too few parents cannot be reported as the peak;
- PLY parsing: ascii and binary, extra properties, empty clouds, and truncated
  files raising rather than silently returning short data.

## License

MIT — see [LICENSE](LICENSE).

## Related

- [pcc-eval-toolkit](https://github.com/Tianhao1314/pcc-eval-toolkit) —
  BD-rate / BD-PSNR, rate–distortion curves, MPEG-CTC-style reporting, and
  bit-exact round-trip verification.
- [pcgcv2-reproduction](https://github.com/Tianhao1314/pcgcv2-reproduction) —
  a reproduction study of PCGCv2, multiscale point cloud geometry compression.

## References

- L. V. Kantorovich, *On the translocation of masses*, Dokl. Akad. Nauk SSSR,
  1942 — the transport distance used here.
- J. Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed.,
  Lawrence Erlbaum, 1988 — the standardised mean difference.
- J. Wang, D. Ding, Z. Li, Z. Ma, *Multiscale Point Cloud Geometry
  Compression*, DCC 2021. [arXiv:2011.03799](https://arxiv.org/abs/2011.03799)
