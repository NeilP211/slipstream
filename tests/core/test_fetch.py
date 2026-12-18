"""Size and checksum logic of the fetcher, on temp files. No network."""

import hashlib
import io
from pathlib import Path

import pytest

from slipstream import fetch
from slipstream.fetch import Artifact, FileSpec


def _spec(path: str, data: bytes) -> FileSpec:
    return FileSpec(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest())


class FakeSource:
    """Serves bytes by URL and records each request (url, offset)."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.calls: list[tuple[str, int]] = []

    def __call__(self, url: str, offset: int):
        self.calls.append((url, offset))
        return io.BytesIO(self.blobs[url][offset:])


def _artifact(files: list[FileSpec], kind: str = "model") -> Artifact:
    return Artifact(
        name="tiny",
        set="dev",
        kind=kind,
        repo="org/tiny",
        revision="0" * 40,
        license="apache-2.0",
        files=files,
    )


def test_sha256_file_matches_hashlib(tmp_path: Path):
    data = b"slipstream" * 100_003
    p = tmp_path / "x.bin"
    p.write_bytes(data)
    assert fetch.sha256_file(p, chunk_size=4096) == hashlib.sha256(data).hexdigest()


def test_verify_missing(tmp_path: Path):
    spec = _spec("a.bin", b"abc")
    assert fetch.verify_file(tmp_path / "a.bin", spec) == "missing"


def test_verify_ok(tmp_path: Path):
    spec = _spec("a.bin", b"abc")
    (tmp_path / "a.bin").write_bytes(b"abc")
    assert fetch.verify_file(tmp_path / "a.bin", spec) == "ok"


def test_verify_size_mismatch_skips_hash(tmp_path: Path, monkeypatch):
    spec = _spec("a.bin", b"abc")
    (tmp_path / "a.bin").write_bytes(b"abcd")

    def boom(*a, **k):
        raise AssertionError("hash must not run when the size is already wrong")

    monkeypatch.setattr(fetch, "sha256_file", boom)
    assert fetch.verify_file(tmp_path / "a.bin", spec) == "size_mismatch"


def test_verify_sha_mismatch_same_size(tmp_path: Path):
    spec = _spec("a.bin", b"abc")
    (tmp_path / "a.bin").write_bytes(b"abd")
    assert fetch.verify_file(tmp_path / "a.bin", spec) == "sha_mismatch"


def test_download_writes_and_verifies(tmp_path: Path):
    data = bytes(range(256)) * 1000
    spec = _spec("w.bin", data)
    src = FakeSource({"u": data})
    dest = tmp_path / "sub" / "w.bin"
    fetch.download("u", dest, spec, opener=src, chunk_size=1000)
    assert dest.read_bytes() == data
    assert not (tmp_path / "sub" / "w.bin.part").exists()
    assert src.calls == [("u", 0)]


def test_download_resumes_from_part_file(tmp_path: Path):
    data = b"0123456789" * 50
    spec = _spec("w.bin", data)
    dest = tmp_path / "w.bin"
    (tmp_path / "w.bin.part").write_bytes(data[:123])
    src = FakeSource({"u": data})
    fetch.download("u", dest, spec, opener=src)
    assert src.calls == [("u", 123)]
    assert dest.read_bytes() == data


def test_download_oversized_part_restarts(tmp_path: Path):
    data = b"abc" * 10
    spec = _spec("w.bin", data)
    (tmp_path / "w.bin.part").write_bytes(b"x" * 100)
    src = FakeSource({"u": data})
    fetch.download("u", tmp_path / "w.bin", spec, opener=src)
    assert src.calls == [("u", 0)]
    assert (tmp_path / "w.bin").read_bytes() == data


def test_download_bad_checksum_raises_and_leaves_no_file(tmp_path: Path):
    data = b"good bytes"
    spec = _spec("w.bin", data)
    src = FakeSource({"u": b"evil bytes"})
    with pytest.raises(fetch.FetchError, match="sha256"):
        fetch.download("u", tmp_path / "w.bin", spec, opener=src)
    assert not (tmp_path / "w.bin").exists()
    assert not (tmp_path / "w.bin.part").exists()


def test_download_short_body_raises(tmp_path: Path):
    data = b"0123456789"
    spec = _spec("w.bin", data)
    src = FakeSource({"u": data[:4]})
    with pytest.raises(fetch.FetchError, match="size"):
        fetch.download("u", tmp_path / "w.bin", spec, opener=src)
    assert not (tmp_path / "w.bin").exists()


def test_fetch_artifact_skips_verified_files(tmp_path: Path):
    a, b = b"aaaa", b"bbbbbb"
    art = _artifact([_spec("a.json", a), _spec("b.safetensors", b)])
    root = tmp_path
    dest_dir = fetch.artifact_dir(art, root)
    dest_dir.mkdir(parents=True)
    (dest_dir / "a.json").write_bytes(a)
    src = FakeSource({fetch.file_url(art, "b.safetensors"): b})
    result = fetch.fetch_artifact(art, root, opener=src)
    assert [u for u, _ in src.calls] == [fetch.file_url(art, "b.safetensors")]
    assert result.downloaded == 1 and result.reused == 1
    assert result.bytes == len(a) + len(b)
    # Second run downloads nothing.
    src2 = FakeSource({})
    result2 = fetch.fetch_artifact(art, root, opener=src2)
    assert src2.calls == [] and result2.reused == 2 and result2.downloaded == 0


def test_fetch_artifact_replaces_corrupt_file(tmp_path: Path):
    good = b"weights!"
    art = _artifact([_spec("m.safetensors", good)])
    d = fetch.artifact_dir(art, tmp_path)
    d.mkdir(parents=True)
    (d / "m.safetensors").write_bytes(b"weightz!")
    src = FakeSource({fetch.file_url(art, "m.safetensors"): good})
    fetch.fetch_artifact(art, tmp_path, opener=src)
    assert (d / "m.safetensors").read_bytes() == good


def test_file_url_model_and_dataset():
    m = _artifact([])
    assert fetch.file_url(m, "config.json") == (
        f"https://huggingface.co/org/tiny/resolve/{'0' * 40}/config.json"
    )
    d = _artifact([], kind="dataset")
    assert fetch.file_url(d, "x/y.parquet") == (
        f"https://huggingface.co/datasets/org/tiny/resolve/{'0' * 40}/x/y.parquet"
    )


def test_artifact_dir_layout(tmp_path: Path):
    assert fetch.artifact_dir(_artifact([]), tmp_path) == tmp_path / "models" / "tiny"
    assert fetch.artifact_dir(_artifact([], kind="dataset"), tmp_path) == tmp_path / "data" / "tiny"


def test_unsafe_paths_rejected(tmp_path: Path):
    art = _artifact([FileSpec(path="../escape.bin", size=1, sha256="0" * 64)])
    with pytest.raises(fetch.FetchError, match="unsafe"):
        fetch.fetch_artifact(art, tmp_path, opener=FakeSource({}))


MANIFEST = """
[[artifact]]
name = "m1"
set = "dev"
kind = "model"
repo = "org/m1"
revision = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
license = "apache-2.0"
files = [
  { path = "config.json", size = 3, sha256 = "SHA_ONE" },
]

[[artifact]]
name = "m2"
set = "bench"
kind = "model"
repo = "org/m2"
revision = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
license = "apache-2.0"
files = [
  { path = "model.safetensors", size = 5, sha256 = "SHA_TWO" },
]
""".replace("SHA_ONE", "1" * 64).replace("SHA_TWO", "2" * 64)


def test_load_manifest_and_select_set(tmp_path: Path):
    p = tmp_path / "models.toml"
    p.write_text(MANIFEST)
    arts = fetch.load_manifest(p)
    assert [a.name for a in arts] == ["m1", "m2"]
    assert arts[0].files[0] == FileSpec("config.json", 3, "1" * 64)
    assert [a.name for a in fetch.select(arts, "dev")] == ["m1"]
    assert [a.name for a in fetch.select(arts, "all")] == ["m1", "m2"]
    with pytest.raises(fetch.FetchError, match="unknown set"):
        fetch.select(arts, "traces")


def test_load_manifest_rejects_bad_entries(tmp_path: Path):
    p = tmp_path / "models.toml"
    p.write_text(MANIFEST.replace("1" * 64, "nothex"))
    with pytest.raises(fetch.FetchError, match="sha256"):
        fetch.load_manifest(p)
    p.write_text(MANIFEST.replace('revision = "a', 'revision = "main"\n#'))
    with pytest.raises(fetch.FetchError, match="revision"):
        fetch.load_manifest(p)


def test_repo_manifest_is_valid():
    arts = fetch.load_manifest(fetch.default_manifest())
    names = [a.name for a in arts]
    assert names == ["smol135", "smol360", "qwen3-0.6b", "wikitext2-test", "qwen3-1.7b", "smol1.7b"]
    assert [a.name for a in fetch.select(arts, "dev")] == [
        "smol135",
        "smol360",
        "qwen3-0.6b",
        "wikitext2-test",
    ]
    for a in arts:
        if a.kind == "model":
            paths = {f.path for f in a.files}
            assert {"config.json", "tokenizer.json", "tokenizer_config.json"} <= paths
            assert any(p.endswith(".safetensors") for p in paths)


def test_cli_fetch_reports_verified_artifacts_offline(tmp_path: Path, capsys):
    from slipstream import cli

    data = b"{}"
    sha = hashlib.sha256(data).hexdigest()
    manifest = tmp_path / "models.toml"
    manifest.write_text(
        MANIFEST.replace("1" * 64, sha)
        .replace("2" * 64, sha)
        .replace("size = 5", "size = 2")
        .replace("size = 3", "size = 2")
    )
    cache = tmp_path / "cache"
    (cache / "models" / "m1").mkdir(parents=True)
    (cache / "models" / "m1" / "config.json").write_bytes(data)
    rc = cli.main(["fetch", "--set", "dev", "--manifest", str(manifest), "--cache", str(cache)])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert rc == 0
    assert last.startswith("fetch dev: 1 artifacts verified (1 files")
    assert "0 downloaded" in last
    assert cli.main(["fetch", "--set", "nope", "--manifest", str(manifest)]) == 1


def test_model_identity_from_the_repo_manifest():
    fp135, ids135 = fetch.model_identity("smol135")
    fp360, ids360 = fetch.model_identity("smol360")
    _, qwen = fetch.model_identity("qwen3-0.6b")
    # different checkpoints never share a fingerprint, even with one tokenizer
    assert fp135 != fp360 and fp135.startswith(b"HuggingFaceTB/SmolLM2-135M-Instruct@")
    assert fp135 == fetch.model_identity("smol135")[0]
    # a model accepts the ids of every pinned model with the same tokenizer.json
    assert "HuggingFaceTB/SmolLM2-135M-Instruct" in ids360 and ids135 == ids360
    assert "Qwen/Qwen3-0.6B" in qwen and not qwen & ids135


def test_model_identity_tracks_checksums_and_unknown_models(tmp_path: Path):
    base = Path(fetch.default_manifest()).read_text()
    m = tmp_path / "models.toml"
    m.write_text(base)
    fp, _ = fetch.model_identity("smol135", m)
    sha = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
    assert sha in base
    m.write_text(base.replace(sha, "0" * 64))
    assert fetch.model_identity("smol135", m)[0] != fp
    fp_dir, ids = fetch.model_identity(str(tmp_path), m)
    assert fp_dir == f"path:{tmp_path.resolve()}".encode() and ids == frozenset()
