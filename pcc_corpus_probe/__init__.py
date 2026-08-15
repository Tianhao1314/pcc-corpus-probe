"""pcc-corpus-probe: multiscale occupancy statistics and corpus shift for point clouds.

    from pcc_corpus_probe import corpus_profile, corpus_shift
    a = corpus_profile("data/train", depth=8)
    b = corpus_profile("data/eval",  depth=8)
    print(corpus_shift(a, b).mean_wasserstein)
"""

from .occupancy_stats import ScaleProfile, cloud_profile, corpus_profile, voxelise
from .pcio import CorpusError, read_cloud, read_ply, write_ply
from .report import markdown_summary, plot_shift, write_report
from .shift import ShiftReport, corpus_shift

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CorpusError",
    "ScaleProfile",
    "ShiftReport",
    "cloud_profile",
    "corpus_profile",
    "corpus_shift",
    "markdown_summary",
    "plot_shift",
    "read_cloud",
    "read_ply",
    "voxelise",
    "write_ply",
    "write_report",
]
