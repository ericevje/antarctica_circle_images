"""The final check page: what it shows comes from the print file, and verdicts are kept."""

import http.client
import io
import json
import threading

import numpy as np
import pytest
from PIL import Image

from antarctica import qa
from antarctica.build import build, read_layout
from antarctica.project import Project, write_frames
from test_replace import frame, scan


@pytest.fixture
def project(tmp_path):
    p = Project(tmp_path)
    p.originals.mkdir(parents=True)
    frames = [frame(n) for n in range(24)]
    for n, f in enumerate(frames):
        (p.originals / f"{f.entity_id}.jpg").write_bytes(scan(40 + 8 * n, n))
    write_frames(p.manifest, frames)
    build(p, tile=40, dpi=100, edge="even")
    return p


def test_photos_are_cut_from_the_print(project):
    c = qa.Check(project)
    art = np.asarray(Image.open(project.out / "circle.png"))
    k = 10
    x, y, w, h = c.boxes[k]
    assert (np.asarray(c.cut(k)) == art[c.pad + y : c.pad + y + h, c.pad + x : c.pad + x + w]).all()
    around = c.cut(k, 1)
    assert around.size == (3 * w, 3 * h)
    assert (np.asarray(around)[h : 2 * h, w : 2 * w] == np.asarray(c.cut(k))).all()
    assert c.cut(0, 1).getpixel((0, 0)) == 255  # past the edge of the paper
    state = c.state()
    assert [p["id"] for p in state["photos"]] == read_layout(project)["frames"] and state["dpi"] == 100


def test_verdicts_are_kept_until_the_photo_changes(project):
    c = qa.Check(project)
    c.mark(3, "flag", "  a scratch,\n top left ")
    c.mark(4, "good")
    c.mark(5, "good")
    c.mark(5, "")
    now = qa.Check(project).state()["photos"]
    assert [(p["verdict"], p["note"]) for p in now[3:6]] == [("flag", "a scratch, top left"), ("good", ""), ("", "")]
    art = Image.open(project.out / "circle.png")
    x, y, w, h = c.boxes[4]
    art.paste(0, (c.pad + x + 5, c.pad + y + 5, c.pad + x + 15, c.pad + y + 15))
    art.save(project.out / "circle.png")
    now = qa.Check(project).state()["photos"]
    assert now[3]["verdict"] == "flag" and now[4]["verdict"] == ""  # it has to be looked at again


def test_the_lines_version_is_checked_by_its_own_list(project):
    order = read_layout(project)["frames"]
    Image.open(project.out / "circle.png").save(project.out / "vertical.png")
    assert qa.Check(project).picture == "circle"  # no list saved with it
    (project.out / "vertical.json").write_text(json.dumps(
        {"tile": 40, "edge": "even", "dpi": 600, "frames": order[::-1], "lines": {order[0]: 2}}))
    c = qa.Check(project)
    assert c.picture == "vertical" and c.ids == order[::-1] and c.state()["photos"][-1]["line"] == 2
    assert qa.Check(project, "circle").ids == order
    c.mark(0, "good")
    assert not any(p["verdict"] for p in qa.Check(project, "circle").state()["photos"])


def test_needs_a_print_that_fits_its_list(project):
    Image.new("L", (90, 90)).save(project.out / "circle.png")
    with pytest.raises(ValueError, match="build it again"):
        qa.Check(project)
    (project.out / "circle.png").unlink()
    with pytest.raises(ValueError, match="no finished print"):
        qa.Check(project)


def test_the_page(project):
    server = qa.serve(project, port=0)  # the page itself comes with the code
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None,
                  {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        return r.status, r.read()

    try:
        assert b"Final check" in ask("GET", "/")[1]
        assert Image.open(io.BytesIO(ask("GET", "/around/9.png")[1])).height == 120
        assert ask("GET", "/photo/24.png")[0] == 404 and ask("GET", "/photo/../qa.csv")[0] == 404
        assert ask("POST", "/mark", {"slot": 2, "verdict": "flag", "note": "x"})[0] == 200
        assert json.loads(ask("GET", "/state.json")[1])["photos"][2]["verdict"] == "flag"
        for bad in ({"slot": 99, "verdict": "good"}, {"slot": -1, "verdict": "good"}, {"slot": 1, "verdict": "?"},
                    {"slot": True, "verdict": "good"}, {"slot": 1}):
            assert ask("POST", "/mark", bad)[0] == 400
        assert ask("GET", "/state.json", Host="example.com")[0] == 403
    finally:
        server.shutdown()
        server.server_close()


def test_pages_are_found_from_a_print_folder(tmp_path):
    assert Project(tmp_path / "prints" / "one").page("picker.html").exists()
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "picker.html").write_text("mine")
    assert Project(tmp_path / "prints" / "one").page("picker.html").read_text() == "mine"
    with pytest.raises(FileNotFoundError):
        Project(tmp_path).page("nothing.html")
