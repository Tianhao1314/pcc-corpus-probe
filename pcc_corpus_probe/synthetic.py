"""Synthetic point clouds with known occupancy structure.

These exist so that the probe can be tested, demonstrated and reasoned about
without any real dataset. That is not only a licensing convenience: the whole
point of a diagnostic is that you know what it should say, and here we do.
The four generators sit at clearly separated points on the sparsity axis:

===================  =================================================
``uniform_cube``     volumetric -- an occupied parent tends to have all
                     eight children occupied, so the occupancy density
                     approaches 8 at levels the sampling can fill
``sphere_shell``     a 2-manifold -- a surface cuts roughly four of a
                     parent's eight children
``plane_patch``      also a 2-manifold, but axis aligned, so it splits
                     children differently from a curved surface
``lidar_rings``      1-manifolds on a surface -- scan lines leave most
                     children of an occupied parent empty, giving the
                     lowest occupancy density of the four
===================  =================================================

Every generator takes an explicit ``seed`` and is fully deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .pcio import write_ply

__all__ = [
    "GENERATORS",
    "uniform_cube",
    "sphere_shell",
    "plane_patch",
    "lidar_rings",
    "generate",
    "make_corpus",
]


def uniform_cube(n_points: int = 60_000, seed: int = 0) -> np.ndarray:
    """Uniform samples of a solid cube -- the densest case."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(int(n_points), 3))


def sphere_shell(n_points: int = 60_000, seed: int = 0, thickness: float = 0.0) -> np.ndarray:
    """Uniform samples of a sphere's surface (a 2-manifold in 3-space)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(int(n_points), 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if thickness > 0:
        v *= 1.0 + rng.uniform(-thickness, thickness, size=(len(v), 1))
    return v


def plane_patch(n_points: int = 60_000, seed: int = 0, tilt: float = 0.0) -> np.ndarray:
    """Uniform samples of a square patch, optionally tilted out of an axis plane."""
    rng = np.random.default_rng(seed)
    uv = rng.uniform(-1.0, 1.0, size=(int(n_points), 2))
    pts = np.column_stack([uv[:, 0], uv[:, 1], np.zeros(len(uv))])
    if tilt:
        c, s = np.cos(tilt), np.sin(tilt)
        rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        pts = pts @ rot.T
    return pts


def lidar_rings(n_points: int = 60_000, seed: int = 0, n_beams: int = 16,
                fov_deg: tuple[float, float] = (-25.0, 15.0),
                range_noise: float = 0.001) -> np.ndarray:
    """A rotating lidar sweep inside a cubic room -- the sparsest case.

    ``n_beams`` elevation angles are swept in azimuth and intersected with the
    inside of the box ``[-1, 1]^3``. The result is a set of scan lines lying on
    the walls: locally one-dimensional structure on a two-dimensional surface,
    which is what makes real lidar data sparse at fine octree levels.

    The scan lines only *read* as one-dimensional at levels fine enough to
    resolve the gap between neighbouring rings. With the default 16 beams over
    a 40-degree field of view the rings separate from about level 6 downwards;
    coarser than that, a wall covered in scan lines is indistinguishable from a
    wall, and the occupancy density correctly reports about 4. This is a
    property of the data, not an artefact -- it is the same reason a real
    sparse lidar corpus and a dense mesh corpus can look alike until you look
    at a fine enough scale.
    """
    rng = np.random.default_rng(seed)
    n_beams = int(n_beams)
    per_beam = max(1, int(n_points) // n_beams)

    elev = np.deg2rad(np.linspace(fov_deg[0], fov_deg[1], n_beams))
    azim = np.linspace(0.0, 2.0 * np.pi, per_beam, endpoint=False)
    e, a = np.meshgrid(elev, azim, indexing="ij")
    d = np.stack([
        np.cos(e) * np.cos(a),
        np.cos(e) * np.sin(a),
        np.sin(e),
    ], axis=-1).reshape(-1, 3)

    # Distance from the origin to the inside of the box along each ray.
    with np.errstate(divide="ignore"):
        t = np.min(1.0 / np.abs(d), axis=1, keepdims=True)
    if range_noise:
        t = t * (1.0 + rng.normal(scale=range_noise, size=t.shape))
    return d * t


GENERATORS = {
    "cube": uniform_cube,
    "sphere": sphere_shell,
    "plane": plane_patch,
    "lidar": lidar_rings,
}


def generate(kind: str, n_points: int = 60_000, seed: int = 0, **kwargs) -> np.ndarray:
    """Dispatch to a named generator."""
    try:
        fn = GENERATORS[kind]
    except KeyError:
        raise ValueError(
            f"unknown generator {kind!r}, expected one of {sorted(GENERATORS)}"
        ) from None
    return fn(n_points=n_points, seed=seed, **kwargs)


def make_corpus(directory, kind: str = "sphere", n_clouds: int = 4,
                n_points: int = 60_000, seed: int = 0, **kwargs) -> Path:
    """Write ``n_clouds`` synthetic clouds as PLY files and return the directory.

    Each cloud gets its own seed, so the corpus has within-corpus variation
    while staying reproducible from ``seed`` alone.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(int(n_clouds)):
        pts = generate(kind, n_points=n_points, seed=seed + i, **kwargs)
        write_ply(directory / f"{kind}_{i:03d}.ply", pts,
                  comment=f"synthetic {kind}, seed={seed + i}, "
                          f"generated by pcc-corpus-probe")
    return directory
