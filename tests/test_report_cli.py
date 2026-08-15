"""The report artefacts and the command line, exercised end to end.

The README promises a specific command produces a figure and a table; this is
the test that keeps that promise true.
"""

import json

import pytest

from pcc_corpus_probe.__main__ import main
from pcc_corpus_probe.occupancy_stats import cloud_profile, corpus_profile
from pcc_corpus_probe.report import markdown_summary, write_report
from pcc_corpus_probe.synthetic import generate, make_corpus


@pytest.fixture
def two_corpora(tmp_path):
    dense = make_corpus(tmp_path / "dense", "cube", n_clouds=2, n_points=40_000, seed=0)
    sparse = make_corpus(tmp_path / "sparse", "lidar", n_clouds=2, n_points=40_000, seed=0)
    return dense, sparse


def test_write_report_produces_all_three_artefacts(tmp_path, two_corpora):
    dense, sparse = two_corpora
    a = corpus_profile(dense, depth=6)
    b = corpus_profile(sparse, depth=6)
    paths = write_report(a, b, tmp_path / "out")

    assert paths["figure"].exists() and paths["figure"].stat().st_size > 5_000
    assert paths["markdown"].exists()
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["a"]["label"] == "dense"
    assert payload["b"]["label"] == "sparse"
    assert len(payload["shift"]["wasserstein"]) == 6


def test_markdown_summary_reports_the_scope_honestly():
    """The limitations paragraph is part of the output, not optional prose."""
    a = cloud_profile(generate("cube", n_points=20_000, seed=1), depth=5, label="A")
    b = cloud_profile(generate("lidar", n_points=20_000, seed=1), depth=5, label="B")
    text = markdown_summary(a, b)
    assert "not a rate-distortion result" in text
    assert "1-Wasserstein" in text
    assert text.count("\n|") >= 5


def test_cli_synth_then_report(tmp_path, capsys):
    a = tmp_path / "a"
    b = tmp_path / "b"
    assert main(["synth", str(a), "--kind", "sphere", "--clouds", "2",
                 "--points", "20000"]) == 0
    assert main(["synth", str(b), "--kind", "lidar", "--clouds", "2",
                 "--points", "20000"]) == 0
    capsys.readouterr()

    assert main(["report", str(a), str(b), "--depth", "6",
                 "--outdir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "Corpus shift report" in out
    assert (tmp_path / "out" / "shift.png").exists()


def test_cli_stats_and_shift(tmp_path, capsys):
    make_corpus(tmp_path / "a", "sphere", n_clouds=2, n_points=20_000, seed=0)
    make_corpus(tmp_path / "b", "cube", n_clouds=2, n_points=20_000, seed=0)

    assert main(["stats", str(tmp_path / "a"), "--depth", "5",
                 "--json", str(tmp_path / "a.json")]) == 0
    assert "| level | grid | occupied |" in capsys.readouterr().out
    assert json.loads((tmp_path / "a.json").read_text())["depth"] == 5

    assert main(["shift", str(tmp_path / "a"), str(tmp_path / "b"),
                 "--depth", "5"]) == 0
    assert "mean 1-Wasserstein" in capsys.readouterr().out


def test_cli_reports_a_missing_directory_as_an_error(tmp_path, capsys):
    assert main(["stats", str(tmp_path / "nope")]) == 2
    assert "error:" in capsys.readouterr().err
