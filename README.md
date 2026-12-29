# Comparing point cloud datasets across scales

[Interactive example](https://tianhao1314.github.io/#experiment) · [Occupancy statistics](pcc_corpus_probe/occupancy_stats.py) · [Distribution distances](pcc_corpus_probe/shift.py) · [Tests](tests/)

Do the training and evaluation datasets have similar spatial structure? I built **pcc-corpus-probe** to compare the distribution of occupied children in octrees at each level. It reads geometry directly from PLY or HDF5 files and runs on a CPU.

**Why keep the distribution?** At level 5 of the synthetic example below, the two datasets have almost the same mean. Their histograms tell a different story.

| Synthetic dataset | Mean occupied children | Parents with exactly four occupied children |
| --- | ---: | ---: |
| Sphere surfaces | 3.935 | 913 / 4,640 (19.7%) |
| Simulated LiDAR scan lines | 3.879 | 1,472 / 1,856 (79.3%) |

The histograms measure geometry. The example uses four generated point clouds per group and makes no prediction about compression performance.

![occupancy density and distribution shift for two synthetic corpora](examples/surfaces_vs_scanlines.png)

## Install and run

```bash
git clone https://github.com/Tianhao1314/pcc-corpus-probe
cd pcc-corpus-probe
python -m pip install -e '.[dev,h5]'
python -m pytest -q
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
natively, `.h5` needs `python -m pip install -e '.[h5]'`.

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
     = the mean number of occupied children per occupied parent,  in [1, 8]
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

**Read the per-level curve.** Fine-scale differences can reveal sampling effects, while coarse differences can reflect scene geometry. The most useful next step is to inspect representative clouds at the levels with the largest differences.

The report includes two averages. the unweighted mean
over levels treats every scale equally, while the parent-weighted mean is
dominated by the fine levels, where nearly all parents live. They can disagree,
and when they do that disagreement is the finding.

Coarse levels hold only a handful of parents, so their per-level distances rest
on very little evidence. Levels with fewer than 100 occupied parents are still
shown in the table but are not eligible to be reported as the peak.

## Interpretation and limitations

- **Sampling matters.** A coarse level can contain very few parents. At fine levels, an undersampled solid can resemble a sparse scan. Check the saturation warning and repeat at a lower depth.
- **Occupancy describes geometry.** Two clouds with identical occupied voxels can have completely different colors or reflectances.
- **Transfer requires an experiment.** Similar histograms do not guarantee that a model will transfer. Use a held-out evaluation to test that hypothesis. There is no calibrated cutoff for an acceptable distance.
- **Synthetic examples isolate variables.** Results from these generators describe the examples only.

## Tests

`pytest -q` runs 61 tests, all on synthetic data. They check the properties the
README claims rather than freezing snapshots:

- a densely sampled axis-aligned plane gives an occupancy density of **exactly
  4.000** at every level, with zero spread — a closed-form case that catches
  octree indexing bugs;
- the child histogram and the occupied-voxel counts agree exactly, and the
  density stays within `[1, 8]` for every generator;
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
  BD-rate / BD-PSNR, rate–distortion curves, matched-quality comparisons and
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
