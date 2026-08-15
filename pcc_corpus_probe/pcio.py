"""Minimal point cloud I/O: PLY (ascii + binary little endian) and HDF5.

Only geometry is read. Attributes are parsed and discarded, because every
statistic in this package is defined on the occupancy pattern alone.

The PLY reader is deliberately written out here rather than pulled in as a
dependency: the package is meant to be droppable into a dataset directory
with nothing but numpy available, and the subset of PLY that point cloud
datasets actually use is small.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

__all__ = [
    "CorpusError",
    "read_ply",
    "write_ply",
    "read_h5",
    "read_cloud",
    "iter_corpus",
    "list_corpus",
]

_PLY_TYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}

_CLOUD_SUFFIXES = (".ply", ".h5", ".hdf5")


class CorpusError(ValueError):
    """Raised when a file or directory cannot be read as point cloud data."""


# --------------------------------------------------------------------------
# PLY
# --------------------------------------------------------------------------

def _parse_ply_header(fh):
    """Return (fmt, elements, header_nbytes).

    ``elements`` is a list of ``(name, count, [(prop_name, type_or_None), ...])``
    where ``type_or_None`` is ``None`` for list properties.
    """
    magic = fh.readline()
    if magic.strip() != b"ply":
        raise CorpusError("not a PLY file (missing 'ply' magic)")

    fmt = None
    elements = []
    nbytes = len(magic)
    while True:
        raw = fh.readline()
        if not raw:
            raise CorpusError("truncated PLY header (no end_header)")
        nbytes += len(raw)
        line = raw.decode("ascii", "replace").strip()
        if not line or line.startswith("comment") or line.startswith("obj_info"):
            continue
        parts = line.split()
        key = parts[0]
        if key == "format":
            fmt = parts[1]
            if fmt not in ("ascii", "binary_little_endian"):
                raise CorpusError(f"unsupported PLY format {fmt!r}")
        elif key == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif key == "property":
            if not elements:
                raise CorpusError("PLY property outside of any element")
            if parts[1] == "list":
                elements[-1][2].append((parts[4], None))
            else:
                dt = _PLY_TYPES.get(parts[1])
                if dt is None:
                    raise CorpusError(f"unknown PLY property type {parts[1]!r}")
                elements[-1][2].append((parts[2], dt))
        elif key == "end_header":
            break
    if fmt is None:
        raise CorpusError("PLY header has no format line")
    return fmt, elements, nbytes


def read_ply(path) -> np.ndarray:
    """Read the vertex positions of a PLY file as an ``(N, 3) float64`` array."""
    path = Path(path)
    with open(path, "rb") as fh:
        fmt, elements, header_nbytes = _parse_ply_header(fh)

        index = next((i for i, e in enumerate(elements) if e[0] == "vertex"), None)
        if index is None:
            raise CorpusError(f"{path.name}: PLY has no 'vertex' element")
        name, count, props = elements[index]
        names = [p[0] for p in props]
        for axis in ("x", "y", "z"):
            if axis not in names:
                raise CorpusError(f"{path.name}: vertex element has no '{axis}' property")
        if count == 0:
            return np.zeros((0, 3), dtype=float)

        if fmt == "ascii":
            xyz = _read_ply_ascii(fh, count, names)
        else:
            xyz = _read_ply_binary(fh, elements[:index], count, props, names)

    if not np.all(np.isfinite(xyz)):
        raise CorpusError(f"{path.name}: vertex coordinates contain NaN or inf")
    return xyz


def _read_ply_ascii(fh, count, names):
    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
    rows = np.empty((count, 3), dtype=float)
    for i in range(count):
        line = fh.readline()
        if not line:
            raise CorpusError(f"truncated PLY body: expected {count} vertices, got {i}")
        f = line.split()
        rows[i] = (float(f[ix]), float(f[iy]), float(f[iz]))
    return rows


def _read_ply_binary(fh, preceding, count, props, names):
    for _, n_before, props_before in preceding:
        if any(t is None for _, t in props_before):
            raise CorpusError("cannot skip a binary PLY element with list properties")
        stride = sum(np.dtype(t).itemsize for _, t in props_before)
        fh.seek(n_before * stride, os.SEEK_CUR)

    if any(t is None for _, t in props):
        raise CorpusError("list properties inside the vertex element are not supported")
    dtype = np.dtype([(n, "<" + t) for n, t in props])
    buf = fh.read(count * dtype.itemsize)
    if len(buf) < count * dtype.itemsize:
        raise CorpusError(
            f"truncated PLY body: expected {count} vertices "
            f"({count * dtype.itemsize} bytes), got {len(buf)}"
        )
    rec = np.frombuffer(buf, dtype=dtype, count=count)
    return np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(float)


def write_ply(path, points, comment: str | None = None) -> Path:
    """Write ``(N, 3)`` positions as a binary little endian PLY file."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    path = Path(path)
    header = ["ply", "format binary_little_endian 1.0"]
    if comment:
        header += [f"comment {line}" for line in comment.splitlines()]
    header += [
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
        "",
    ]
    with open(path, "wb") as fh:
        fh.write("\n".join(header).encode("ascii"))
        fh.write(struct.pack("<%df" % points.size, *points.ravel(order="C")))
    return path


# --------------------------------------------------------------------------
# HDF5
# --------------------------------------------------------------------------

def read_h5(path, dataset: str | None = None) -> np.ndarray:
    """Read positions from an HDF5 file. Requires ``h5py``.

    If ``dataset`` is not given, the first dataset whose trailing dimension is
    at least 3 is used, and its first three columns are taken as x, y, z.
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise CorpusError(
            "reading .h5 point clouds needs h5py: pip install 'pcc-corpus-probe[h5]'"
        ) from exc

    path = Path(path)
    with h5py.File(path, "r") as fh:
        if dataset is not None:
            if dataset not in fh:
                raise CorpusError(f"{path.name}: no dataset named {dataset!r}")
            arr = np.asarray(fh[dataset])
        else:
            found = []
            fh.visititems(lambda n, o: found.append((n, o))
                          if isinstance(o, h5py.Dataset) else None)
            arr = None
            for _, obj in found:
                if obj.ndim >= 2 and obj.shape[-1] >= 3:
                    arr = np.asarray(obj)
                    break
            if arr is None:
                raise CorpusError(
                    f"{path.name}: found no dataset shaped (..., >=3); "
                    "pass an explicit dataset name"
                )
    arr = np.asarray(arr, dtype=float).reshape(-1, arr.shape[-1])
    return np.ascontiguousarray(arr[:, :3])


# --------------------------------------------------------------------------
# Corpus level helpers
# --------------------------------------------------------------------------

def read_cloud(path) -> np.ndarray:
    """Read one point cloud, dispatching on the file suffix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ply":
        return read_ply(path)
    if suffix in (".h5", ".hdf5"):
        return read_h5(path)
    raise CorpusError(f"{path.name}: unsupported suffix {suffix!r} "
                      f"(expected one of {_CLOUD_SUFFIXES})")


def list_corpus(directory, recursive: bool = True) -> list[Path]:
    """Sorted list of point cloud files under ``directory``."""
    directory = Path(directory)
    if not directory.is_dir():
        raise CorpusError(f"{directory} is not a directory")
    pattern = "**/*" if recursive else "*"
    files = [p for p in directory.glob(pattern)
             if p.is_file() and p.suffix.lower() in _CLOUD_SUFFIXES]
    if not files:
        raise CorpusError(
            f"{directory} contains no {'/'.join(_CLOUD_SUFFIXES)} files"
        )
    return sorted(files)


def iter_corpus(directory, recursive: bool = True):
    """Yield ``(name, points)`` for every point cloud under ``directory``."""
    directory = Path(directory)
    for path in list_corpus(directory, recursive):
        yield str(path.relative_to(directory)), read_cloud(path)
