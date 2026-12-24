"""Full scans, with a stand-in for the M2M API so nothing touches the network."""

import io
import json
import urllib.error

import pytest

from antarctica import cli, earthexplorer as ee, scans
from antarctica.project import Frame, Project, write_frames

A, B = "ARCA000001V0001", "ARCA000002V0001"
TIFF = b"II*\0" + b"x" * 96


def option(entity, product="High Resolution", available=True, size=2_000_000_000):
    return {"entityId": entity, "id": "p1", "productName": product, "filesize": size,
            "available": available}


class Reply(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}


@pytest.fixture
def usgs(monkeypatch):
    """Answers by endpoint; a list is used up one call at a time."""
    calls = []
    answers = {
        "login-token": "KEY", "logout": None,
        "dataset-search": [{"datasetId": "other", "datasetAlias": "wrong"},
                           {"datasetId": ee.DATASET, "datasetAlias": "antarctic"}],
        "download-options": [option(A), option(B), option(A, "Medium Resolution", False)],
        "download-request": {"availableDownloads": [{"url": "https://dds.cr.usgs.gov/a"}]},
    }

    def request(url, data=None, headers=None, **_):
        name = url.removeprefix(scans.API)
        calls.append((name, json.loads(data), headers))
        answer = answers[name]
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"data": answer, "errorCode": None}).encode()

    monkeypatch.setattr(ee, "request", request)
    monkeypatch.setattr(ee, "rest", lambda: None)
    monkeypatch.setattr(scans.time, "sleep", lambda s: None)
    for name in (scans.USERNAME, scans.TOKEN):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scans.urllib.request, "urlopen", lambda *a, **k: Reply(TIFF))
    return answers, calls


@pytest.fixture
def run(tmp_path):
    write_frames(Project(tmp_path).manifest, [Frame(A), Frame(B)])
    (tmp_path / ".env").write_text("# mine\nUSGS_USERNAME=me\nUSGS_M2M_TOKEN='SECRET'\n")
    return lambda *a: cli.main(["--root", str(tmp_path), "scans", *a])


def test_listing_downloads_nothing(usgs, run, tmp_path, capsys):
    run()
    out = capsys.readouterr().out
    assert "2 of 2 photos" in out and "High Resolution: 2 photos, 4.00 GB" in out
    assert "SECRET" not in out and not (tmp_path / "data").exists()
    names = [c[0] for c in usgs[1]]
    assert "download-request" not in names and names[-1] == "logout"


def test_token_only_goes_to_the_login(usgs, run):
    run("--download", "--product", "high")
    for name, sent, headers in usgs[1]:
        assert ("SECRET" in json.dumps([sent, headers])) == (name == "login-token")
        assert headers.get("X-Auth-Token") == (None if name == "login-token" else "KEY")


def test_says_when_env_is_missing(usgs, run, tmp_path):
    (tmp_path / ".env").unlink()
    with pytest.raises(SystemExit, match="USGS_M2M_TOKEN"):
        run()
    assert not usgs[1]


def test_download_skips_what_is_here(usgs, run, tmp_path):
    folder = tmp_path / "data" / "scans" / "high-resolution"
    run("--download", "--product", "high", "--limit", "1")
    assert [p.name for p in folder.iterdir()] == [f"{A}.tif"]
    run("--download", "--product", "high")
    assert (folder / f"{B}.tif").read_bytes() == TIFF
    assert sum(c[0] == "download-request" for c in usgs[1]) == 2


def test_download_needs_one_product(usgs, run):
    with pytest.raises(SystemExit, match="--product"):
        run("--download")


def test_waits_for_a_scan_being_prepared(usgs):
    usgs[0]["download-request"] = {"availableDownloads": [], "preparingDownloads": [{}]}
    usgs[0]["download-retrieve"] = {"available": [{"url": "https://dds.cr.usgs.gov/b"}]}
    with scans.Session("me", "SECRET") as s:
        assert scans.address(s, scans.Scan(A, "p1", "High", 0, True)).endswith("/b")


def test_error_shows_the_reason(usgs, run):
    body = io.BytesIO(b'{"errorCode": "AUTH_INVALID", "errorMessage": "bad token"}')
    usgs[0]["login-token"] = urllib.error.HTTPError("u", 401, "no", {}, body)
    with pytest.raises(SystemExit, match="AUTH_INVALID: bad token"):
        run()


def test_says_when_the_account_cannot_download(usgs, run):
    usgs[0]["download-options"] = urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO(b"<html>"))
    with pytest.raises(SystemExit, match="ask for M2M access"):
        run()


def test_logs_in_again_before_the_key_runs_out(usgs, monkeypatch):
    with scans.Session("me", "SECRET") as s:
        s.since -= scans.KEY_LIFE + 1
        scans.dataset_name(s)
    assert [c[0] for c in usgs[1]] == ["login-token", "login-token", "dataset-search", "logout"]


@pytest.mark.parametrize("reply", [Reply(b"<html>"), Reply(TIFF, 999)])
def test_bad_downloads_leave_nothing(usgs, monkeypatch, tmp_path, reply):
    monkeypatch.setattr(scans.urllib.request, "urlopen", lambda *a, **k: reply)
    with pytest.raises((OSError, ValueError)):
        scans.save("https://dds.cr.usgs.gov/a", tmp_path / A)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("url", ["https://example.com/a", "http://dds.cr.usgs.gov/a",
                                 "https://evilusgs.gov/a"])
def test_only_downloads_from_usgs(tmp_path, url):
    with pytest.raises(ValueError):
        scans.save(url, tmp_path / A)


def scene(n, **changes):
    return {"entityId": f"ARCA000132V{n:04d}", "browse": [{"browsePath": f"https://ims.cr.usgs.gov/browse/r/{n}.jpg"}],
            "metadata": [{"fieldName": "Coordinates", "value": "-77.5 , 161.2"},
                         {"fieldName": "Acquisition Date", "value": "1963/02/09"}], **changes}


def test_search_results_become_frames():
    assert scans.frame_from(scene(1)) == Frame("ARCA000132V0001", "1963-02-09", "-77.5, 161.2",
                                               "https://ims.cr.usgs.gov/browse/r/1.jpg")
    nowhere = [{"fieldName": "Coordinates", "value": "0 , 0"}]
    assert scans.frame_from(scene(1, metadata=nowhere)).coordinates == ""
    assert scans.frame_from(scene(1, entityId="../../x")) is None
    assert scans.frame_from(scene(1, browse=[{"browsePath": "https://example.com/a.jpg"}])) is None
    assert scans.frame_from(scene(1, browse=[])) is None


def test_finder_picks_random_vertical_photos(usgs, tmp_path):
    usgs[0]["scene-search"] = {"totalHits": 5000, "results": [scene(n) for n in range(90)]
                               + [scene(1, entityId="ARCA000132VX001")]}
    (tmp_path / ".env").write_text("USGS_USERNAME=me\nUSGS_M2M_TOKEN=SECRET\n")
    inner = tmp_path / "prints" / "one"  # .env may be in a folder above
    inner.mkdir(parents=True)
    with scans.photo_search(inner) as find:
        got = list(find(4, 3, {"ARCA000132V0005"}))
    assert len(got) == 12 and not {"ARCA000132V0005", "ARCA000132VX001"} & {f.entity_id for f in got}
    asked = [c[1] for c in usgs[1] if c[0] == "scene-search"][2:]
    assert len({a["startingNumber"] for a in asked}) == 4
    assert {a["sceneFilter"]["metadataFilter"]["value"] for a in asked} <= set(scans.VERTICAL)
    assert usgs[1][-1][0] == "logout"


def test_more_photos_from_one_flight(usgs):
    usgs[0]["scene-search"] = {"totalHits": 9, "results": [scene(n) for n in range(8)]
                               + [scene(1, entityId="ARCA000132VX001"), scene(1, entityId="ARCA999932V0001")]}
    with scans.Session("me", "SECRET") as s:
        got = scans.Finder(s).near(Frame("ARCA000132V0003"), 5, {"ARCA000132V0003"})
        assert len(scans.Finder(s).near(Frame("ARCA000132V0003"), 50, set())) == 8
    assert len({f.entity_id for f in got}) == 5
    assert all(f.entity_id.startswith("ARCA000132V0") and f.entity_id != "ARCA000132V0003" for f in got)
    only = next(c[1] for c in usgs[1] if c[0] == "scene-search")["sceneFilter"]["metadataFilter"]
    assert only == {"filterType": "value", "filterId": scans.ENTITY, "value": "ARCA000132V", "operand": "like"}


def test_search_falls_back_without_a_token(usgs, tmp_path, monkeypatch):
    monkeypatch.setattr(ee, "random_frames", lambda *a: ["old way", *a])
    said = []
    with scans.photo_search(tmp_path, said.append) as find:
        assert find(1, 2, set()) == ["old way", 1, 2, set()]
    assert "slower" in said[0] and not usgs[1]
