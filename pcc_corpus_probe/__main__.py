"""Command-line interface.

    python -m pcc_corpus_probe stats  DIR              [--depth 8]
    python -m pcc_corpus_probe shift  DIR_A DIR_B      [--depth 8]
    python -m pcc_corpus_probe report DIR_A DIR_B      [--depth 8] [--outdir DIR]
    python -m pcc_corpus_probe synth  DIR --kind sphere [--clouds 4] [--points 60000]
"""

from __future__ import annotations

import argparse
import json
import sys

from .occupancy_stats import corpus_profile
from .pcio import CorpusError
from .report import markdown_summary, write_report
from .shift import corpus_shift
from .synthetic import GENERATORS, make_corpus


def _stats_table(profile) -> str:
    lines = [
        f"{profile.label}: {profile.n_clouds} cloud(s), {profile.n_points:,} points, "
        f"depth {profile.depth}, {profile.saturation:.2f} points per occupied voxel",
        "",
    ]
    if profile.undersampled():
        lines += [
            "warning: fewer than 2 points per occupied voxel at the finest level -- "
            "the fine levels below measure sampling density, not geometry. "
            "Re-run with a smaller --depth.",
            "",
        ]
    lines += [
        "| level | grid | occupied | density | std | sparsity |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for i, lvl in enumerate(profile.levels):
        lines.append(
            f"| {lvl} | {2 ** int(lvl)}^3 | {profile.occupied[lvl]:,} | "
            f"{profile.density[i]:.3f} | {profile.density_std[i]:.3f} | "
            f"{profile.sparsity[lvl]:.3e} |"
        )
    return "\n".join(lines)


def _shift_table(report) -> str:
    lines = [
        f"{report.a_label}  vs  {report.b_label}",
        "",
        "| level | density A | density B | 1-Wasserstein | Cohen's d |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, lvl in enumerate(report.levels):
        lines.append(
            f"| {lvl} | {report.density_a[i]:.3f} | {report.density_b[i]:.3f} | "
            f"{report.wasserstein[i]:.3f} | {report.cohens_d[i]:+.3f} |"
        )
    lines += [
        "",
        f"mean 1-Wasserstein {report.mean_wasserstein:.3f} children "
        f"(parent-weighted {report.weighted_wasserstein:.3f}); "
        f"peak at level {report.peak_level} ({report.peak_wasserstein:.3f}).",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pcc_corpus_probe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--depth", type=int, default=8,
                        help="octree depth, i.e. a 2**depth cubic grid (default: 8)")
        sp.add_argument("--limit", type=int, default=None,
                        help="use at most this many clouds per corpus")

    s = sub.add_parser("stats", help="occupancy statistics of one corpus")
    s.add_argument("directory"); add_common(s)
    s.add_argument("--json", default=None, help="also write the profile as JSON")

    d = sub.add_parser("shift", help="distribution shift between two corpora")
    d.add_argument("dir_a"); d.add_argument("dir_b"); add_common(d)

    r = sub.add_parser("report", help="figure + Markdown + JSON for two corpora")
    r.add_argument("dir_a"); r.add_argument("dir_b"); add_common(r)
    r.add_argument("--outdir", default="corpus_shift_report")
    r.add_argument("--title", default=None)

    g = sub.add_parser("synth", help="write a synthetic corpus of PLY files")
    g.add_argument("directory")
    g.add_argument("--kind", default="sphere", choices=sorted(GENERATORS))
    g.add_argument("--clouds", type=int, default=4)
    g.add_argument("--points", type=int, default=60_000)
    g.add_argument("--seed", type=int, default=0)

    a = p.parse_args(argv)
    try:
        if a.cmd == "synth":
            out = make_corpus(a.directory, a.kind, a.clouds, a.points, a.seed)
            print(f"wrote {a.clouds} {a.kind} cloud(s) to {out}")
            return 0

        if a.cmd == "stats":
            prof = corpus_profile(a.directory, a.depth, limit=a.limit)
            print(_stats_table(prof))
            if a.json:
                with open(a.json, "w", encoding="utf-8") as fh:
                    json.dump(prof.as_dict(), fh, indent=2)
                print(f"\nwrote {a.json}")
            return 0

        pa = corpus_profile(a.dir_a, a.depth, limit=a.limit)
        pb = corpus_profile(a.dir_b, a.depth, limit=a.limit)
        if a.cmd == "shift":
            print(_shift_table(corpus_shift(pa, pb)))
        else:
            paths = write_report(pa, pb, a.outdir, a.title)
            print(markdown_summary(pa, pb))
            for kind, path in paths.items():
                print(f"wrote {kind}: {path}")
    except CorpusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
