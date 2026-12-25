"""Plain photos are left out while there is anything better, and tones are kept."""

import json

import pytest

from antarctica import gather, make
from antarctica.gather import goals, good_rolls, ready, spill
from antarctica.interest import Look
from antarctica.pool import Measured, is_plain, write_pool
from antarctica.progress import Progress, bar
from antarctica.project import Project, read_frames, write_frames
from antarctica.select import pick_even, tone
from test_replace import frame


def photo(n, brightness, outlines=1.0, roll=None):
    return Measured(frame(n, roll or f"r{n}"), brightness, 12, "", Look(outlines, 3, 0.3))


def fill(project, *photos):
    write_pool(project.pool, {m.frame.entity_id: m for m in photos})


def test_plain_is_judged_on_its_own():
    assert is_plain(photo(1, 220, 0.1)) and not is_plain(photo(1, 220, 0.5))
    assert not is_plain(photo(1, 10, 0.1))  # open water
    assert is_plain(Measured(frame(1), 220, 3)) and not is_plain(Measured(frame(1), 220, 12))


def test_goals_keep_the_tones_of_the_last_circle(tmp_path):
    p = Project(tmp_path)
    photos = [photo(n, 230) for n in range(9)] + [photo(9, 20)]
    fill(p, *photos)
    assert sum(goals(p, 10).values()) == 10 and set(goals(p, 10).values()) == {0, 1}
    p.layout.write_text(json.dumps({"frames": [m.frame.entity_id for m in photos]}))
    assert goals(p, 10) == {tone(230): 9, tone(20): 1}
    assert goals(p, 24) == {t: 2 for t in range(12)}  # another size: start even


def test_no_tone_goes_over_its_goal():
    many = [(100, 0.9, frame(n, f"r{n}")) for n in range(20)] + [(220, 0.1, frame(30, "x"))]
    got = pick_even(many, [100], 15, goals={tone(100): 4, tone(220): 3})
    assert sorted(b for b, _, _ in got) == [100, 100, 100, 220]


def test_gaps_move_to_the_nearest_tone():
    got = spill({11: 5, 10: 5, 9: 5}, {11: 1, 10: 5, 9: 2}, {11: 1, 9: 5, 8: 9, 0: 50})
    assert {t: n for t, n in got.items() if n} == {11: 2, 10: 5, 9: 7, 8: 1}
    assert sum(got.values()) == 15
    assert sum(spill({11: 5}, {}, {3: 2}).values()) == 2  # not enough anywhere


def test_ready_leaves_plain_photos_out(tmp_path):
    p = Project(tmp_path)
    fill(p, photo(1, 220), photo(2, 220, 0.1), photo(3, 100))
    wanted = {tone(220): 5}
    assert ready(p, wanted) == {tone(220): 1} and ready(p, wanted, plain=True) == {tone(220): 2}


def test_good_rolls_have_features_in_a_missing_tone(tmp_path):
    p = Project(tmp_path)
    fill(p, photo(1, 220, roll="good"), photo(2, 220, 0.1, "good"), photo(3, 220, 0.1, "plain"),
         photo(4, 100, roll="grey"), photo(5, 220, roll="best"),
         *(photo(10 + n, 220, roll="full") for n in range(6)),
         *(photo(20 + n, 220, 1.0 if n == 0 else 0.1, "poor") for n in range(12)))
    assert [f.roll for f in good_rolls(p, {tone(220)})] == ["best", "good"]
    assert [f.roll for f in good_rolls(p, {tone(220)}, {"best"})] == ["good"]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Ten dark and ten bright photos wanted; bright ones with features are only on roll "hit"."""
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    known = {}

    def measured(project, f, _=None):
        project.candidates.mkdir(parents=True, exist_ok=True)
        (project.candidates / f"{f.entity_id}.jpg").write_bytes(b"")
        return known[f.entity_id]

    def add(m):
        known[m.frame.entity_id] = m
        return m.frame

    number = iter(range(1000))

    class Find:
        asked = 0

        def __call__(self, pages, per_page, skip):
            for _ in range(pages):
                n = next(number)
                yield add(photo(n, 220 if n % 2 else 60, 0.1 if n % 2 else 1.0))

        def near(self, seed, count, skip):
            if seed.roll != "hit":
                return []  # the other rolls have just the one photo
            self.asked += 1
            return [add(photo(next(number), 220, 1.0, "hit")) for _ in range(count)]

    monkeypatch.setattr(gather, "measure", measured)
    monkeypatch.setattr(gather, "crops", lambda project, inset: {
        i.stem: (known[i.stem].brightness, None) for i in project.images()})
    monkeypatch.setattr(make, "goals", lambda project, count: {tone(60): 10, tone(220): 10})
    return p, Find(), known


@pytest.mark.parametrize("spare_dark", [True, False])
def test_gather_puts_features_before_tone(archive, spare_dark, monkeypatch):
    p, find, known = archive
    first = photo(5000, 220, 1.0, "hit")
    known[first.frame.entity_id] = first
    fill(p, first)
    if not spare_dark:  # then only plain photos are left for the last gaps
        monkeypatch.setattr(make, "spill", lambda wanted, have, spare: dict(have))
    make.gather(p, 20, 60, 3, say=lambda s: None, find=find)
    got = [known[f.entity_id] for f in read_frames(p.manifest)]
    assert len(got) == 20 and find.asked >= 1
    bright = [m for m in got if m.brightness == 220]
    assert sum(m.frame.roll == "hit" for m in bright) == 6  # as many as one roll may give
    assert len(bright) == (6 if spare_dark else 10)
    assert sum(is_plain(m) for m in got) == (0 if spare_dark else 4)


def test_a_photo_between_two_tones_is_not_refused_forever(archive):
    p, find, known = archive
    edge = photo(1, 213.34)  # 213.3 in pool.csv, which is the tone below
    known[edge.frame.entity_id] = edge
    fill(p, edge)
    assert tone(213.34) != tone(213.3)
    assert gather.choose(p, 1, say=lambda s: None, wanted={tone(213.3): 1}) == 1


def test_a_photo_in_the_circle_between_two_tones(archive, monkeypatch):
    """Exact brightness says its tone is full, pool.csv says it isn't; they must agree."""
    p, find, known = archive
    inside, new = photo(1, 64.0), photo(2, 60)
    known[inside.frame.entity_id], known[new.frame.entity_id] = inside, new
    fill(p, inside, new)
    write_frames(p.manifest, [inside.frame])
    (p.originals / f"{inside.frame.entity_id}.jpg").write_bytes(b"")
    monkeypatch.setattr(gather, "crops", lambda *a: {inside.frame.entity_id: (63.987, None)})
    assert tone(63.987) != tone(64.0)
    assert gather.choose(p, 1, say=lambda s: None, wanted={tone(60): 1, tone(64): 1}) == 1


def test_choosing_never_goes_on_without_adding_anything(archive, monkeypatch):
    p, find, known = archive
    fill(p, photo(1, 60))
    calls = []
    monkeypatch.setattr(make, "choose", lambda *a, **k: calls.append(1) or 0)
    with pytest.raises(ValueError, match="ran out"):
        make.gather(p, 5, 0, 3, say=lambda s: None)
    assert len(calls) <= 4 * make.IDLE


def test_make_shows_progress_without_searching(archive, monkeypatch):
    p, find, known = archive
    for n in range(20):
        m = photo(n, 220 if n % 2 else 60)
        known[m.frame.entity_id] = m
    fill(p, *known.values())
    steps = []
    monkeypatch.setattr(make, "plan", lambda inches, dpi: (20, 40))
    monkeypatch.setattr(make, "build", lambda *a, **k: None)
    monkeypatch.setattr(make, "verify", lambda *a: [("size", True, "")])
    make.make(p, 2, 100, pages=0, say=steps.append, look=False, lines=0)
    assert [s for s in steps if s.startswith("Choose") and "20/20" in s]
    assert "20 of 20" not in p.out.joinpath("progress.html").read_text()  # it went on to the end
    assert "Done." in p.out.joinpath("progress.html").read_text()


def test_progress_page(tmp_path):
    said = []
    p = Progress(tmp_path / "out" / "progress.html", "A <print>", said.append)
    p.show("Search", 3, 12, "gaps can be filled", tones=[(213, 234, 3, 12), (0, 21, 0, 0)])
    p.photo("ARCA000001V0001", 220, "plain")
    page = p.path.read_text()
    assert "3 of 12" in page and "A &lt;print&gt;" in page and "http-equiv" in page
    assert "213–234" in page and "0–21<" not in page and "1 plain" in page
    assert "3/12" in said[0]
    p.end("Done.", [("size", True, "36 in"), ("margin", False, "grey")])
    page = p.path.read_text()
    assert "http-equiv" not in page and "FAILED margin" in page and "✓ size" in page
    assert bar(1, 2, 4) == "[##--] 1/2" and bar(0, 0, 4) == "[####] 0/0"
    Progress().show("Build", 0, 1, "x")  # without a page it does nothing


def test_plain_photos_are_not_offered_as_replacements(tmp_path, monkeypatch):
    from antarctica import replace
    p = Project(tmp_path)
    old, good, plain = photo(1, 220), photo(2, 221), photo(3, 220, 0.1)
    known = {m.frame.entity_id: m for m in (old, good, plain)}
    write_frames(p.manifest, [old.frame])
    write_pool(p.pool, {i: m for i, m in known.items() if m is not old})
    monkeypatch.setattr(replace, "crops", lambda *a: {old.frame.entity_id: (220, None)})
    monkeypatch.setattr(replace, "looks", lambda current: [(220, old.look)])
    monkeypatch.setattr(replace, "measure", lambda project, f: known[f.entity_id])
    got = replace.find(p, [old.frame.entity_id], pages=0)[old.frame.entity_id]
    assert [m.frame for m in got] == [good.frame]
