"""The look at every photo before lines are drawn, and getting new photos to replace bad ones."""

import json
import shutil
import threading
import time
from contextlib import contextmanager

import pytest

from antarctica import gather, make, qa, vertical
from antarctica.build import read_layout
from antarctica.interest import Look
from antarctica.pool import Measured, read_pool, write_pool
from antarctica.project import Project, read_frames
from antarctica.replace import replace_all
from test_make import usgs  # noqa: F401
from test_replace import frame

QUIET = {"say": lambda s: None}


def spare(n, brightness, roll=None):
    f = frame(n, roll or f"roll{n}")
    return Measured(f, brightness, 12, "", Look(1, 3, 0.3), 9)


def test_match_shares_photos_out_and_never_goes_far():
    some = {m.frame.entity_id: m for m in (spare(1, 100), spare(2, 104), spare(3, 160))}
    got = gather.match({"a": 101, "b": 102, "c": 140}, some)
    assert {m.frame.entity_id for k in "ab" for m in got[k]} == {frame(1).entity_id, frame(2).entity_id}
    assert got["c"] == []  # 160 is 20 levels off
    assert gather.match({"a": 100}, some, keep_off={"a": {"roll1", "roll2"}}) == {"a": []}
    full = ["roll1"] * gather.PER_ROLL
    assert [m.brightness for m in gather.match({"a": 100}, some, full)["a"]] == [104]


@pytest.fixture
def archive(monkeypatch):
    """Gives a photo of brightness 250, 249, 248... for each one asked for."""
    asked = []

    @contextmanager
    def photo_search(root, say=print):
        def find(pages, per_page, skip):
            for _ in range(pages * per_page):
                asked.append(250 - len(asked))
                yield frame(500 + len(asked), f"new{len(asked)}")
        yield find

    monkeypatch.setattr(gather, "photo_search", photo_search)
    monkeypatch.setattr(gather, "measure", lambda project, f: spare(int(f.entity_id[4:10]),
                                                                    750 - int(f.entity_id[4:10]), f.roll))
    monkeypatch.setattr(gather, "ROUND", 2)
    return asked


def test_new_photos_are_fetched_until_one_is_close(archive, tmp_path):
    p = Project(tmp_path)
    write_pool(p.pool, {m.frame.entity_id: m for m in (spare(1, 100), spare(2, 200))})
    assert gather.stock(p, {"gap": 170}, [], pages=200, **QUIET) == []
    assert any(abs(m.brightness - 170) <= gather.CLOSE for m in gather.spares(p, set()).values())
    assert 60 < len(archive) < 120  # it stopped once there was some choice


def test_nothing_is_fetched_when_there_is_enough(archive, tmp_path):
    p = Project(tmp_path)
    write_pool(p.pool, {m.frame.entity_id: m for m in (spare(n, 100 + n) for n in range(5))})
    assert gather.stock(p, {"gap": 100}, [], **QUIET) == [] and archive == []


def test_a_gap_nothing_fits_is_reported(archive, tmp_path):
    assert gather.stock(Project(tmp_path), {"gap": 20}, [], pages=4, **QUIET) == ["gap"]


def test_photos_measured_before_the_blur_check_are_looked_at_again(archive, tmp_path):
    p = Project(tmp_path)
    old = [spare(n, 750 - n) for n in range(600, 604)]
    for m in old:
        m.detail = None
    write_pool(p.pool, {m.frame.entity_id: m for m in old})
    assert gather.spares(p, set()) == {}
    assert gather.stock(p, {"gap": 149}, [], **QUIET) == [] and archive == []


FINISHED = []  # a small print, made once and copied for each test


@pytest.fixture
def small(usgs, tmp_path, tmp_path_factory, monkeypatch):  # noqa: F811
    monkeypatch.setattr(qa, "SETTLE", 0.05)
    if not FINISHED:
        FINISHED.append(tmp_path_factory.mktemp("finished"))
        make.make(Project(FINISHED[0]), 2, 100, look=False, lines=0, **QUIET)
    shutil.copytree(FINISHED[0], tmp_path / "print")
    return Project(tmp_path / "print")


def test_replacing_moves_nothing_else(small):
    before = read_layout(small)["frames"]
    bad, level = [before[4], before[5], before[12]], {i: m.brightness for i, m in read_pool(small.pool).items()}
    assert replace_all(small, bad, **QUIET) == []
    after = read_layout(small)["frames"]
    assert [k for k, (a, b) in enumerate(zip(before, after)) if a != b] == [4, 5, 12]
    pool = read_pool(small.pool)
    assert all(abs(pool[after[k]].brightness - level[before[k]]) <= gather.CLOSE + 1 for k in (4, 5, 12))
    assert set(bad) <= {f.entity_id for f in read_frames(small.rejects)}
    assert set(after) == {f.entity_id for f in read_frames(small.manifest)} == {f.stem for f in small.images()}
    make.build(small)
    assert dict((w, ok) for w, ok, _ in make.verify(small, 2, 100))["neighbors"]


def test_every_photo_is_good_before_lines_are_drawn(small, monkeypatch):
    seen, drew = [], []
    real = qa.serve

    def serve(*args, **kw):
        """Someone who flags two photos on the first round, and likes the rest."""
        server = real(*args, **kw)

        def person():
            desk, last = server.desk, 0
            while not drew and time.time() < stop:
                if desk.round != last and not desk.busy:
                    last, waiting = desk.round, desk.check.given("")
                    seen.append(waiting)
                    for i in waiting:
                        desk.check.mark(desk.check.ids.index(i), "flag" if last == 1 and len(flagged) < 2
                                        and not flagged.append(i) else "good")
                time.sleep(0.01)

        flagged, stop = [], time.time() + 60
        serve.flagged = flagged
        threading.Thread(target=person, daemon=True).start()
        return server

    def lines(project, count, down, say, progress, spares=True):
        check = qa.Check(project, "circle")
        drew.append((check.given("") + check.given("flag"), set(check.ids), spares, count))

    monkeypatch.setattr(qa, "serve", serve)
    monkeypatch.setattr(make, "draw_lines", lines)
    monkeypatch.setattr(make, "verify_lines", lambda project, inches: [("lines", True, "")])
    results = make.make(small, 2, 100, port=0, **QUIET)
    assert all(ok for _, ok, _ in results) and results[-1][0] == "lines"
    (left, inside, spares, count), = drew
    assert left == [] and not spares and count == 1  # all judged good, and no unseen photo may come in
    assert len(seen[0]) == len(inside) and len(seen[1]) == 2  # then just the new ones
    assert not inside & set(serve.flagged)


def test_no_lines_if_a_flagged_photo_cant_be_replaced(small, monkeypatch):
    bad = read_frames(small.manifest)[3]
    make.qa.Check(small, "circle").mark(read_layout(small)["frames"].index(bad.entity_id), "flag")
    monkeypatch.setattr(make, "replace_all", lambda project, ids, *a, **k: ids)
    monkeypatch.setattr(make, "draw_lines", lambda *a, **k: pytest.fail("drew lines"))
    from antarctica.project import write_frames
    write_frames(small.rejects, [bad])
    with pytest.raises(ValueError, match="search for more"):
        make.make(small, 2, 100, look=False, **QUIET)


def test_a_photo_someone_liked_is_not_taken_out_as_plain(small):
    pool = read_pool(small.pool)
    frames = read_frames(small.manifest)
    for f in frames[:2]:
        pool[f.entity_id].brightness, pool[f.entity_id].detail = 150, 0.5
    write_pool(small.pool, pool)
    c = qa.Check(small, "circle")
    c.mark(c.ids.index(frames[0].entity_id), "good")
    gather.weed(small, **QUIET)
    left = {f.entity_id for f in read_frames(small.manifest)}
    assert frames[0].entity_id in left and frames[1].entity_id not in left


def test_verdicts_on_the_lines_version_count_for_the_same_photo_in_make(small):
    c = qa.Check(small, "circle", carry=True)
    c.marks = {("vertical", c.ids[0]): {"verdict": "good", "note": "", "pixels": "x"}}
    assert c.verdict(0)[0] == "good" and c.verdict(1)[0] == ""


def test_an_earlier_picture_with_lines_is_kept(small):
    assert vertical.put_away(small) is None and not vertical.drawn(small, 3, False)
    small.out.joinpath("vertical.png").write_bytes(b"one")
    small.out.joinpath("vertical.json").write_text(json.dumps({"of": vertical.origin(small, 3, False)}))
    assert vertical.drawn(small, 3, False) and not vertical.drawn(small, 4, False)
    small.out.joinpath("vertical.tif").write_bytes(b"for the printer")
    assert vertical.put_away(small).name == "lines-1"
    assert (small.out / "lines-1" / "vertical.tif").exists() and not (small.out / "vertical.tif").exists()
    small.out.joinpath("vertical.png").write_bytes(b"two")
    assert vertical.put_away(small).name == "lines-2"
    assert (small.out / "lines-1" / "vertical.png").read_bytes() == b"one"
