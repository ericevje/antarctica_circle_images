"""The unattended pipeline, with a stand-in for USGS so nothing touches the network."""

import io

import numpy as np
import pytest
from PIL import Image

from antarctica import cli, earthexplorer as ee, make
from antarctica.checks import problem
from antarctica.pool import Measured, read_pool, write_pool
from antarctica.project import Frame, Project, is_photo, read_frames
from test_replace import frame, scan


@pytest.fixture
def usgs(monkeypatch):
    """An endless archive, light to dark, where every tenth frame is unexposed."""
    made = iter(range(10_000))

    def random_frames(pages, per_page, skip, rng=None):
        for _ in range(pages * per_page):
            n = next(made)
            yield frame(n, f"r{n // 2}")

    def download(f):
        n = int(f.entity_id[4:10])
        if n % 10:
            return scan(20 + 37 * n % 210, n)
        out = io.BytesIO()
        Image.new("L", (800, 723)).save(out, "JPEG")
        return out.getvalue()

    monkeypatch.setattr(ee, "PAUSE", 0)
    monkeypatch.delenv("USGS_M2M_TOKEN", raising=False)
    monkeypatch.setattr(ee, "random_frames", random_frames)
    monkeypatch.setattr(ee, "download", download)
    monkeypatch.setattr(make, "PHOTO", 40)
    monkeypatch.setattr(make, "PATIENCE", 2)  # this archive has nothing near white
    monkeypatch.setattr(make.time, "sleep", lambda s: None)


def test_plan_for_the_print():
    assert make.plan(36, 600) == (1257, 540) and make.plan(36, 300) == (314, 540)


def test_make_from_nothing(usgs, tmp_path, capsys):
    cli.main(["--root", str(tmp_path), "make", "2", "--dpi", "100", "--no-qa", "--lines", "0"])
    out = capsys.readouterr().out
    assert "FAILED" not in out and out.count("  ok ") == 11
    frames = read_frames(Project(tmp_path).manifest)
    assert len(frames) == make.plan(2, 100)[0]
    assert not any(int(f.entity_id[4:10]) % 10 == 0 for f in frames)  # no blank ones
    cli.main(["--root", str(tmp_path), "make", "2", "--dpi", "100", "--no-qa", "--lines", "0"])  # again: nothing to find
    assert read_frames(Project(tmp_path).manifest) == frames


def test_make_says_when_photos_run_out(usgs, tmp_path):
    with pytest.raises(SystemExit, match="more --pages"):
        cli.main(["--root", str(tmp_path), "make", "2", "--dpi", "100", "--no-qa", "--lines", "0", "--pages", "5"])


def test_make_gives_up_when_usgs_is_down(usgs, tmp_path, monkeypatch):
    def down(*args):
        raise OSError("no network")
    monkeypatch.setattr(ee, "random_frames", down)
    with pytest.raises(SystemExit, match="no network"):
        cli.main(["--root", str(tmp_path), "make", "2", "--dpi", "100", "--no-qa", "--lines", "0"])


@pytest.mark.parametrize("damage, what", [
    (lambda a: a[::-1], "gradient"), (lambda a: a[:, ::-1], "placement"),
    (lambda a: a[:-9, :-9], "size"), (lambda a: 255 - a, "margin")])
def test_verify_catches_a_bad_print(usgs, tmp_path, damage, what):
    p = Project(tmp_path)
    make.make(p, 2, 100, say=lambda s: None, look=False, lines=0)
    path = p.out / "circle.png"
    a = np.asarray(Image.open(path))
    Image.fromarray(damage(a).copy()).save(path, dpi=(100, 100))
    assert what in [w for w, passed, _ in make.verify(p, 2, 100) if not passed]
    Image.fromarray(a).save(path, dpi=(72, 72))
    assert [w for w, passed, _ in make.verify(p, 2, 100) if not passed] == ["resolution"]


def test_slates_are_known_by_their_ids(tmp_path):
    slate, photo = Frame("ARCA035232VX002"), Frame("ARCA035232V0002")
    assert not is_photo(slate.entity_id) and is_photo(photo.entity_id)
    assert not ee.is_vertical(slate) and ee.is_vertical(photo)
    write_pool(tmp_path / "p.csv", {f.entity_id: Measured(f, 9, 9) for f in (slate, photo)})
    pool = read_pool(tmp_path / "p.csv")
    assert pool[slate.entity_id].problem == "slate" and not pool[photo.entity_id].problem


def test_blank_frames():
    assert problem(Image.new("L", (540, 540), 0)) == "blank"
    dark = np.tile(np.linspace(0, 12, 540).astype(np.uint8), (540, 1))  # black water, barely lit
    assert problem(Image.fromarray(dark)) == ""
