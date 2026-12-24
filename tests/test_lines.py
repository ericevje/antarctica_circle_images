"""Lines that run across photos, using made-up coasts whose position is known."""

import math

import numpy as np
import pytest
from PIL import Image

from antarctica import runs
from antarctica.lines import CAP, strength, trace, traces
from antarctica.project import Project


def coast(height=0.0, slope=0.0, turn=0, n=546, light=200, dark=40, seed=0, wave=0.0):
    """Light above, dark below. `height` is from the center, as a share of the width."""
    y, x = (np.mgrid[:n, :n] + 0.5) / n - 0.5
    a = np.where(y < height + slope * x + wave * np.sin(x * 25), light, dark).astype(float)
    a += np.random.default_rng(seed).normal(0, 3, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)).rotate(turn)


def test_trace_follows_a_coast():
    t = trace(coast(0.1, 0.2).resize((272, 272)), 0)
    x = (np.arange(272) + 0.5) / 272 - 0.5
    assert np.abs(t.y / 272 - (0.1 + 0.2 * x))[5:-5].max() < 0.01
    assert strength(t.step) > 100


def test_no_line_in_plain_or_upside_down_photos():
    plain = coast(light=120, dark=120)
    assert max(strength(t.step) for t in traces(plain)) < runs.CLEAR < CAP
    assert strength(trace(coast(turn=180).resize((272, 272)), 0).step) < runs.CLEAR


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("tilt, zoom", [(0, 1.08), (6, 1.16), (-12, 1.25)])
def test_a_piece_shows_the_line_where_it_was_planned(turn, tilt, zoom):
    im = coast(0.02, math.tan(math.radians(tilt)), turn)
    t = trace(im.resize((273, 273), Image.BOX), -turn % 360 + tilt)
    w, cx, cy = 270 / zoom, 4.0, -7.0
    left, right = (t.y[round(273 / 2 + cx + side * w / 2) - (side > 0)] for side in (-1, 1))
    (a, _), (b, _) = runs.ends(runs.tile(im, t.angle, w, cx, cy))
    assert abs(a - (left - cy) / w) < 0.015 and abs(b - (right - cy) / w) < 0.015


def test_joins_and_longest():
    flat = lambda y: ((y, 0), (y, 0))
    assert runs.joins([flat(0), flat(0.1)]) == [(pytest.approx(54), 0)]
    assert runs.longest([(2, 3), (2, 3), (50, 0), (1, 1)]) == 3
    assert runs.longest([(2, 40)]) == 1 and runs.longest([]) == 1


def test_experiment_joins_coasts(tmp_path, monkeypatch):
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    rng = np.random.default_rng(2)
    for k in range(8):
        film = Image.new("L", (800, 723))
        film.paste(coast(rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2), 90 * (k % 4), 640, seed=k), (103, 37))
        film.paste(255, (0, 688, 800, 723))
        film.save(p.originals / f"ARCA{k:06d}V0001.png")
    monkeypatch.setattr(runs, "BEAM", 60)
    before = {f.name: f.read_bytes() for f in p.originals.iterdir()}
    scores, _ = runs.experiment(p, photos=8, rows=1, length=5, trials=20, say=lambda s: None)
    assert scores == [5]
    assert Image.open(p.out / "lines.png").size == (5 * 540, 540)
    ids = [line.split(",")[2] for line in (p.out / "lines.csv").read_text().splitlines()[1:]]
    assert len(set(ids)) == 5
    assert before == {f.name: f.read_bytes() for f in p.originals.iterdir()}
