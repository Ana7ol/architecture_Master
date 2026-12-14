import sys
from itertools import pairwise

import pytest

from architecture_master.motion import _pages, render_movie

GRAPH = {
    "name": "A < B & C",
    "nodes": [
        {"id": "x", "op": "input", "shape": ["B", 3]},
        {"id": "out", "op": "linear", "inputs": ["x"], "params": {"out_features": 2}},
    ],
}


def test_shots_cover_every_transition_once():
    for length in (1, 2, 5, 6, 9, 12, 31, 512):
        shots = _pages(length)
        assert all(1 <= len(shot) <= 5 for shot in shots)
        assert [edge for shot in shots for edge in pairwise(shot)] == list(pairwise(range(length)))


def test_missing_motion_extra_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "manim", None)
    with pytest.raises(ValueError, match=r"\[motion\]"):
        render_movie(GRAPH, tmp_path / "out.mp4")
    assert not list(tmp_path.iterdir())


def test_motion_validates_before_rendering(tmp_path):
    with pytest.raises(ValueError, match="mp4"):
        render_movie(GRAPH, tmp_path / "out.gif")
    with pytest.raises(ValueError, match="unknown block"):
        render_movie(GRAPH, tmp_path / "out.mp4", focus="missing")


def test_motion_encodes_a_changing_scene_and_cleans_up(tmp_path, monkeypatch):
    m = pytest.importorskip("manim")
    import av

    monkeypatch.chdir(tmp_path)
    original = m.config.media_dir, m.config.pixel_width, m.config.frame_rate
    out = tmp_path / "out.mp4"
    assert render_movie(GRAPH, out) == out
    assert (m.config.media_dir, m.config.pixel_width, m.config.frame_rate) == original
    assert list(tmp_path.iterdir()) == [out]

    with av.open(str(out)) as movie:
        stream = movie.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (1280, 720)
        assert float(stream.average_rate) == pytest.approx(24, abs=0.1)
        frames = movie.decode(stream)
        first = next(frames).to_image()
        last = list(frames)[-1].to_image()
        assert first.tobytes() != last.tobytes()
