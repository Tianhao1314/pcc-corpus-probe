"""PLY reading and writing, including the failure modes that matter."""

import numpy as np
import pytest

from pcc_corpus_probe.pcio import (
    CorpusError,
    list_corpus,
    read_cloud,
    read_ply,
    write_ply,
)
from pcc_corpus_probe.synthetic import generate, make_corpus

ASCII_PLY = """ply
format ascii 1.0
comment written by hand
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
0.0 0.0 0.0 255 0 0
1.5 -2.0 3.25 0 255 0
-1.0 4.0 0.5 0 0 255
"""


def test_binary_roundtrip(tmp_path):
    pts = generate("sphere", n_points=1_000, seed=0)
    path = write_ply(tmp_path / "s.ply", pts)
    back = read_ply(path)
    assert back.shape == pts.shape
    np.testing.assert_allclose(back, pts.astype(np.float32), rtol=0, atol=0)


def test_ascii_with_extra_properties(tmp_path):
    """Colour properties are parsed and discarded; geometry is unaffected."""
    path = tmp_path / "a.ply"
    path.write_text(ASCII_PLY, encoding="ascii")
    np.testing.assert_allclose(
        read_ply(path),
        [[0.0, 0.0, 0.0], [1.5, -2.0, 3.25], [-1.0, 4.0, 0.5]],
    )


def test_empty_vertex_element(tmp_path):
    path = write_ply(tmp_path / "e.ply", np.zeros((0, 3)))
    assert read_ply(path).shape == (0, 3)


def test_comment_survives_the_header(tmp_path):
    path = write_ply(tmp_path / "c.ply", generate("plane", n_points=10, seed=0),
                     comment="synthetic plane")
    assert b"comment synthetic plane" in path.read_bytes()[:400]
    assert len(read_ply(path)) == 10


@pytest.mark.parametrize("body,message", [
    (b"not a ply at all\n", "magic"),
    (b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n", "end_header"),
    (b"ply\nformat ascii 1.0\nelement face 1\nproperty float x\nend_header\n", "vertex"),
])
def test_malformed_ply_raises(tmp_path, body, message):
    path = tmp_path / "bad.ply"
    path.write_bytes(body)
    with pytest.raises(CorpusError, match=message):
        read_ply(path)


def test_truncated_binary_body_is_caught(tmp_path):
    """A short read must raise rather than silently return fewer points."""
    path = write_ply(tmp_path / "t.ply", generate("plane", n_points=100, seed=0))
    raw = path.read_bytes()
    path.write_bytes(raw[:-40])
    with pytest.raises(CorpusError, match="truncated"):
        read_ply(path)


def test_unsupported_suffix(tmp_path):
    path = tmp_path / "cloud.txt"
    path.write_text("1 2 3\n")
    with pytest.raises(CorpusError, match="unsupported suffix"):
        read_cloud(path)


def test_list_corpus_is_sorted_and_recursive(tmp_path):
    make_corpus(tmp_path / "root", "plane", n_clouds=2, n_points=10, seed=0)
    make_corpus(tmp_path / "root" / "nested", "plane", n_clouds=2, n_points=10, seed=5)
    files = list_corpus(tmp_path / "root")
    assert len(files) == 4
    assert files == sorted(files)
    assert len(list_corpus(tmp_path / "root", recursive=False)) == 2


def test_list_corpus_rejects_a_file_and_an_empty_directory(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(CorpusError, match="no .* files"):
        list_corpus(tmp_path / "empty")
    path = write_ply(tmp_path / "x.ply", generate("plane", n_points=5, seed=0))
    with pytest.raises(CorpusError, match="not a directory"):
        list_corpus(path)
