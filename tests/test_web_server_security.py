from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from urllib.parse import quote

import pytest

from pipeline.thumbnails import thumbnail_rel_path_for_source
from pipeline.web import covers, handlers_dq, study_images
from pipeline.web.server import create_server


@pytest.fixture
def secure_web_server(tmp_path: Path):
    (tmp_path / "web").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text(
        "<!doctype html><html><head><title>RUSH</title></head><body>ok</body></html>",
        encoding="utf-8",
    )
    (tmp_path / "data" / "runs").mkdir(parents=True)
    (tmp_path / "data" / "runs" / "index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "policy-graph" / "Generative_AI" / "v0.1").mkdir(parents=True)
    (tmp_path / "policy-graph" / "Generative_AI" / "v0.1" / "root.md").write_text(
        "# Root", encoding="utf-8"
    )
    (tmp_path / "docs" / "visuals").mkdir(parents=True)
    (tmp_path / "docs" / "visuals" / "foo.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8"
    )
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "test_web_server.py").write_text("secret", encoding="utf-8")
    (tmp_path / "pipeline" / "web").mkdir(parents=True)
    (tmp_path / "pipeline" / "web" / "server.py").write_text("secret", encoding="utf-8")

    server = create_server(host="127.0.0.1", port=0, repo_root=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _request(server, method: str, path: str) -> tuple[int, bytes, dict[str, str]]:
    host, port = server.server_address
    conn = http.client.HTTPConnection(host, port, timeout=2)
    conn.request(method, path)
    response = conn.getresponse()
    body = response.read()
    headers = {key.lower(): value for key, value in response.getheaders()}
    conn.close()
    return response.status, body, headers


def test_root_serves_web_index(secure_web_server) -> None:
    status, body, _headers = _request(secure_web_server, "GET", "/")

    assert status == 200
    assert b"<title>RUSH" in body


@pytest.mark.parametrize(
    "path",
    [
        "/.env",
        "/.git/HEAD",
        "/web/.git/HEAD",
        "/data",
        "/data/",
        "/data/runs/",
        "/tests/test_web_server.py",
        "/pipeline/web/server.py",
    ],
)
def test_forbidden_static_paths_return_404(secure_web_server, path: str) -> None:
    status, _body, _headers = _request(secure_web_server, "GET", path)

    assert status == 404


def test_whitelisted_data_file_served(secure_web_server) -> None:
    status, body, _headers = _request(secure_web_server, "GET", "/data/runs/index.json")

    assert status == 200
    assert json.loads(body.decode("utf-8")) == {}


def test_api_health_still_works(secure_web_server) -> None:
    status, body, _headers = _request(secure_web_server, "GET", "/api/health")

    assert status == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["status"] == "ok"
    # The site is public: the health response names no folder on the host.
    assert set(payload) == {"status", "server_version", "started_at"}


def test_job_state_and_logs_are_not_served_as_files(secure_web_server, tmp_path: Path) -> None:
    """Job files record command lines and absolute paths of the host."""
    runs = tmp_path / "data" / "runs"
    (runs / "_jobs").mkdir(exist_ok=True)  # the server creates it at start
    (runs / "_jobs" / "job-abc.json").write_text(
        json.dumps({"job_id": "job-abc", "argv": [str(tmp_path / ".venv" / "bin" / "python")]}),
        encoding="utf-8",
    )
    (runs / "_jobs" / "job-abc.log").write_text(f"wrote {tmp_path}/out\n", encoding="utf-8")
    (runs / "_archive-20260101").mkdir()
    (runs / "_archive-20260101" / "run_manifest.json").write_text("{}", encoding="utf-8")
    (runs / "run-1" / "scoring").mkdir(parents=True)
    (runs / "run-1" / "scoring" / "misalignment.json").write_text("{}", encoding="utf-8")
    (runs / "run-1" / "to-jobs").symlink_to(runs / "_jobs", target_is_directory=True)

    for path in (
        "/data/runs/_jobs/job-abc.json",
        "/data/runs/_jobs/job-abc.log",
        "/data/runs/%5Fjobs/job-abc.json",
        "/data/runs//_jobs/job-abc.log",
        "/data/runs/_jobs/",
        "/data/runs/_archive-20260101/run_manifest.json",
        "/data/runs/run-1/to-jobs/job-abc.json",
    ):
        for method in ("GET", "HEAD"):
            status, body, _headers = _request(secure_web_server, method, path)
            assert status == 404, (method, path, status)
            assert str(tmp_path).encode("utf-8") not in body

    # Runs themselves are still served: the pages read these files.
    for path in ("/data/runs/index.json", "/data/runs/run-1/scoring/misalignment.json"):
        status, _body, _headers = _request(secure_web_server, "GET", path)
        assert status == 200, path


def test_study_images_are_served_but_final_ones_only_after_their_reading(secure_web_server, tmp_path: Path) -> None:
    """Final images are read once, at the end. Nobody can look at one before that."""
    photos, training, digits, flags = (f"/data/images/{name}/" for name in (
        "genai-classification/study-1000", "genai-classification/study-training", "mnist-classification/study-1000",
        "mnist-classification/hidden-rule-simple-500"))
    # A file system may take other spellings for the same name, so each one exists here.
    spellings = ("fin1k_0001.jpg", "FIN1K_0001.jpg", "\ufb01n1k_0001.jpg", "Val1k_0001.jpg", "notes.jpg")
    images = {photos: ("val1k_0001.jpg", *spellings), training: ("trn2k_1520.jpg", "Trn2k_0001.jpg"),
              digits: ("val1k_0001.png", "fin1k_0001.png", "fin1k_10001.png", "trn2k_10001.png"),
              flags: ("hr1_training_001.png", "hr3_validation_500.png", "hr3_final_001.png", "hr3_reserve_001.png")}
    for url, names in images.items():
        folder = tmp_path / url.strip("/")
        folder.mkdir(parents=True)
        for name in names:
            (folder / name).write_bytes(b"image")
    (tmp_path / photos.strip("/") / "val1k_0002.jpg").symlink_to("fin1k_0001.jpg")

    def is_served(address):
        found = {_request(secure_web_server, method, address)[0] for method in ("GET", "HEAD")}
        assert found in ({200}, {404}), address
        return found == {200}

    def served():
        return [name for url, names in images.items() for name in names if is_served(url + quote(name))]

    always = ["val1k_0001.jpg", "trn2k_1520.jpg", "val1k_0001.png", "trn2k_10001.png", "hr1_training_001.png", "hr3_validation_500.png"]
    assert served() == always
    for name in ("%66in1k_0001.jpg", "val1k_0002.jpg", "", "x/val1k_0001.jpg"):
        assert not is_served(photos + name), name
    folder = tmp_path / "data/final-readings/final-20261222T000000-abcdef"
    folder.mkdir(parents=True)
    (folder / "answers.json").write_text(json.dumps(dict(images=["fin1k_0001", "fin1k_10001"])))
    for live, status in ((True, "stopped"), (False, "completed"), (True, "completed")):
        (folder / "final.json").write_text(json.dumps(dict(area="MNIST_Digits", live=live, status=status)))
        study_images._images_of.cache_clear()
        # The same ID in another dataset is another image, and stays closed.
        opened = ["fin1k_0001.png", "fin1k_10001.png"] if live and status == "completed" else []
        assert sorted(served()) == sorted([*always, *opened])


def test_a_photo_on_the_private_list_leaves_only_blurred(secure_web_server, tmp_path: Path) -> None:
    from io import BytesIO

    from PIL import Image

    photos, digits, older = (f"data/images/{name}/" for name in (
        "genai-classification/study-training", "mnist-classification/study-1000", "genai-classification/source-datasets/set"))
    thumbnail = thumbnail_rel_path_for_source(older + "a.jpg").as_posix()
    files = [photos + "trn2k_0001.jpg", photos + "trn2k_0002.jpg", digits + "trn2k_0001.png", older + "a.jpg", older + "b.jpg", thumbnail]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        # Fine stripes, so that a blurred copy cannot look like the photo.
        Image.effect_mandelbrot((90, 60), (-3, -2.5, 2, 2.5), 100).convert("RGB").save(tmp_path / name)
    manifest = tmp_path / "data/images/genai-classification/manifests/combined_labels.portable.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("\n".join(json.dumps(dict(sample_id=one, repo_rel_path=f"{older}{one}.jpg", split="dev_golden")) for one in "ab"))

    def blurred():
        out = []
        for name in files:
            status, body, headers = _request(secure_web_server, "GET", "/" + name)
            assert status == 200 and int(headers["content-length"]) == len(body)
            assert _request(secure_web_server, "HEAD", "/" + name)[2]["content-length"] == str(len(body))
            if body != (tmp_path / name).read_bytes():
                assert Image.open(BytesIO(body)).size == (320, 213)
                out.append(name)
        return out

    assert blurred() == []
    (tmp_path / covers.LIST).write_text(json.dumps(dict(covered=["trn2k_0001", "a", "gone"])))
    assert blurred() == [photos + "trn2k_0001.jpg", older + "a.jpg", thumbnail]
    # An older photo that no id leads to stands there by its path.
    (tmp_path / covers.LIST).write_text(json.dumps(dict(covered=["trn2k_0001", "gone"], files=[older + "a.jpg"])))
    assert blurred() == [photos + "trn2k_0001.jpg", older + "a.jpg", thumbnail]
    # The folders of the source files and of their thumbnails also hold the photos that a study was drawn
    # from, final ones among them.
    (tmp_path / older / "c.jpg").write_bytes(b"image")
    assert [_request(secure_web_server, "GET", f"/{older}{name}")[0] for name in ("b.jpg", "c.jpg", "B.jpg", "")] == [200, 404, 404, 404]
    small = thumbnail_rel_path_for_source(older + "c.jpg").as_posix()
    (tmp_path / small).write_bytes(b"image")
    assert _request(secure_web_server, "GET", "/" + small)[0] == 404


@pytest.mark.parametrize("finals", [["fin1k_0001", "fin1k_0002"], ["fin1k_10001", "fin1k_10002"]])
def test_a_pass_over_final_images_opens_with_its_reading(
        secure_web_server, tmp_path: Path, monkeypatch, finals: list[str]) -> None:
    """Its files name the label of each image, and scoring it on request would publish them too."""
    monkeypatch.setattr(handlers_dq, "RUNS_ROOT", tmp_path / "data/runs")
    monkeypatch.setattr(handlers_dq, "_auto_score_run", lambda run_id: pytest.fail("scored"))
    run = tmp_path / "data/runs/20261222T220842-c41af8cf"
    (run / "scoring").mkdir(parents=True)
    for name in ("label_votes.jsonl", "llm_outputs.jsonl", "scoring/misalignment.json", "scoring/decision_quality.json"):
        (run / name).write_text("{}")
    (run / "run_manifest.json").write_text(json.dumps(dict(
        run_id=run.name, area="MNIST_Digits", policy_graph_version="MNIST_Digits.v0.0", sample_ids=finals)))

    def answers():
        files = {_request(secure_web_server, method, f"/data/runs/{run.name}/{name}")[0] for method in ("GET", "HEAD")
                 for name in ("run_manifest.json", "label_votes.jsonl", "scoring/misalignment.json")}
        listed = json.loads(_request(secure_web_server, "GET", "/api/decision-quality?area=MNIST_Digits")[1])["runs"]
        runs = json.loads(_request(secure_web_server, "GET", "/api/runs?area=MNIST_Digits")[1])["runs"]
        return files, len(listed), len(runs)

    assert answers() == ({404}, 0, 0)
    status, body, _headers = _request(secure_web_server, "GET", f"/api/insights?run_id={run.name}")
    assert status == 404 and b"opens when its final reading is complete" in body
    folder = tmp_path / "data/final-readings/final-20261222T000000-abcdef"
    folder.mkdir(parents=True)
    (folder / "answers.json").write_text(json.dumps(dict(images=finals)))
    for status, expected in (("stopped", ({404}, 0, 0)), ("completed", ({200}, 1, 1))):
        (folder / "final.json").write_text(json.dumps(dict(area="MNIST_Digits", live=True, status=status)))
        study_images._images_of.cache_clear()
        secure_web_server.answers.forget()  # A visit a moment later.
        assert answers() == expected


def test_a_run_file_leaves_without_the_folders_of_this_host(secure_web_server, tmp_path: Path) -> None:
    """Judge passes store where their image list was. Scoring needs that path, a reader does not."""
    run = tmp_path / "data/runs/run-1"
    run.mkdir()
    (run / "chart.png").write_bytes(b"\x89PNG\xff")
    assert _request(secure_web_server, "GET", "/data/runs/run-1/chart.png")[1] == b"\x89PNG\xff"
    # The host's disk may take any spelling of a name, so the name does not decide.
    for name in ("run_manifest.json", "run_manifest.JSON", "llm_outputs.jsonl", "notes.log"):
        (run / name).write_text(json.dumps(dict(sample_manifest_path=f"{tmp_path}/study/list.jsonl", beside=f"{tmp_path}-ui/list", sign="→")))
        status, body, headers = _request(secure_web_server, "GET", f"/data/runs/run-1/{name}")
        found = json.loads(body)
        # A folder whose name only begins the same is another one.
        assert (status, found.pop("beside")) == (200, f"{tmp_path}-ui/list")
        assert found == dict(sample_manifest_path="<repo>/study/list.jsonl", sign="→")
        assert headers["cache-control"] == "no-store" and int(headers["content-length"]) == len(body)


def test_whitelisted_policy_graph_file_served(secure_web_server) -> None:
    status, body, _headers = _request(
        secure_web_server, "GET", "/policy-graph/Generative_AI/v0.1/root.md"
    )

    assert status == 200
    assert body == b"# Root"


def test_whitelisted_docs_visual_served(secure_web_server) -> None:
    status, body, _headers = _request(secure_web_server, "GET", "/docs/visuals/foo.svg")

    assert status == 200
    assert body.startswith(b"<svg")


def test_head_root_has_no_body(secure_web_server) -> None:
    status, body, _headers = _request(secure_web_server, "HEAD", "/")

    assert status == 200
    assert body == b""
