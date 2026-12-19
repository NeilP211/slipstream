"""Download pinned model and data files and verify their size and sha256.

The manifest (`models.toml` at the repository root) pins every artifact to a full
revision and lists each file with its size and sha256. Files land in
`~/.cache/slipstream/{models,data}/<name>/` (override with SLIPSTREAM_CACHE).
Only the Python standard library is used, so this runs before any heavy install.

Trace artifacts (`kind = "trace"`) are plain URLs (a GitHub release asset or a raw file at a
commit). Their files may start unpinned (no size and sha256): the first fetch downloads them,
and `pin_manifest` writes the observed size and sha256 back into the manifest
(`source = "first-fetch"`). From then on they are verified like every other file.
"""

from __future__ import annotations

import hashlib
import os
import re
import tomllib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

HF = "https://huggingface.co"
CHUNK = 1 << 20
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

Opener = Callable[[str, int], BinaryIO]


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FileSpec:
    path: str
    size: int | None  # None: an unpinned trace file, pinned on first fetch
    sha256: str | None
    url: str | None = None  # trace files only

    @property
    def pinned(self) -> bool:
        return self.sha256 is not None


@dataclass(frozen=True)
class Artifact:
    name: str
    set: str
    kind: str  # "model", "dataset" or "trace"
    repo: str
    revision: str
    license: str
    files: list[FileSpec] = field(default_factory=list)


@dataclass
class FetchResult:
    artifact: Artifact
    downloaded: int = 0
    reused: int = 0
    bytes: int = 0
    pinned: list[FileSpec] = field(default_factory=list)  # first-fetch pins, for pin_manifest


def default_manifest() -> Path:
    here = Path(__file__).resolve().parents[2] / "models.toml"
    return here if here.exists() else Path.cwd() / "models.toml"


def cache_root() -> Path:
    env = os.environ.get("SLIPSTREAM_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "slipstream"


def load_manifest(path: Path) -> list[Artifact]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    arts = []
    for entry in raw.get("artifact", []):
        name = entry["name"]
        kind = entry["kind"]
        if kind not in ("model", "dataset", "trace"):
            raise FetchError(f"{name}: kind must be model, dataset or trace")
        if kind == "trace":
            if not entry["revision"]:
                raise FetchError(f"{name}: revision (a tag or commit) is required")
        elif not _HEX40.match(entry["revision"]):
            raise FetchError(f"{name}: revision must be a full 40-character commit id")
        files = []
        for fe in entry["files"]:
            where = f"{name}/{fe['path']}"
            url = fe.get("url")
            if kind == "trace":
                if not isinstance(url, str) or not url.startswith("https://"):
                    raise FetchError(f"{where}: trace files need an https url")
                if ("size" in fe) != ("sha256" in fe):
                    raise FetchError(f"{where}: give both size and sha256, or neither")
            if "sha256" not in fe and kind == "trace":
                files.append(FileSpec(fe["path"], None, None, url=url))
                continue
            if not _HEX64.match(fe["sha256"]):
                raise FetchError(f"{where}: sha256 must be 64 hex characters")
            if not isinstance(fe["size"], int) or fe["size"] < 0:
                raise FetchError(f"{where}: bad size")
            files.append(FileSpec(fe["path"], fe["size"], fe["sha256"], url=url))
        arts.append(
            Artifact(
                name=name,
                set=entry["set"],
                kind=entry["kind"],
                repo=entry["repo"],
                revision=entry["revision"],
                license=entry["license"],
                files=files,
            )
        )
    return arts


def select(arts: list[Artifact], set_name: str) -> list[Artifact]:
    if set_name == "all":
        return list(arts)
    chosen = [a for a in arts if a.set == set_name]
    if not chosen:
        known = sorted({a.set for a in arts})
        raise FetchError(f"unknown set {set_name!r}; the manifest defines {known} and 'all'")
    return chosen


def _file_sha(art: Artifact, path: str) -> str | None:
    return next((f.sha256 for f in art.files if f.path == path), None)


def model_identity(name: str, manifest: Path | None = None) -> tuple[bytes, frozenset[str]]:
    """Prefix-cache fingerprint and accepted trace tokenizer ids of a model.

    A pinned model is fingerprinted by repo, revision and the sha256 of every safetensors file,
    so two checkpoints never share cached blocks. It accepts its own repo id and the repo id of
    every other pinned model whose tokenizer.json has the same sha256. A model that is not in
    the manifest (a plain directory) is fingerprinted by its resolved path and accepts no id."""
    arts = [a for a in load_manifest(manifest or default_manifest()) if a.kind == "model"]
    art = next((a for a in arts if a.name == name), None)
    if art is None:
        return f"path:{Path(name).expanduser().resolve()}".encode(), frozenset()
    shas = sorted(f.sha256 for f in art.files if f.path.endswith(".safetensors"))
    digest = hashlib.blake2b("\n".join([art.repo, art.revision, *shas]).encode(), digest_size=16)
    tok = _file_sha(art, "tokenizer.json")
    ids = {art.repo} | {a.repo for a in arts if tok and _file_sha(a, "tokenizer.json") == tok}
    return f"{art.repo}@{digest.hexdigest()}".encode(), frozenset(ids)


def file_url(art: Artifact, path: str) -> str:
    if art.kind == "trace":
        return next(f.url for f in art.files if f.path == path)
    prefix = f"{HF}/datasets" if art.kind == "dataset" else HF
    return f"{prefix}/{art.repo}/resolve/{art.revision}/{path}"


def artifact_dir(art: Artifact, root: Path) -> Path:
    return root / ("models" if art.kind == "model" else "data") / art.name


def _safe_join(base: Path, rel: str) -> Path:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise FetchError(f"unsafe file path in manifest: {rel!r}")
    return base.joinpath(*p.parts)


def sha256_file(path: Path, chunk_size: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def verify_file(path: Path, spec: FileSpec) -> str:
    """Return "ok", "missing", "size_mismatch" or "sha_mismatch". Size is checked first."""
    if not spec.pinned:
        raise FetchError(f"{spec.path}: not pinned, nothing to verify against")
    if not path.is_file():
        return "missing"
    if path.stat().st_size != spec.size:
        return "size_mismatch"
    if sha256_file(path) != spec.sha256:
        return "sha_mismatch"
    return "ok"


def http_open(url: str, offset: int) -> BinaryIO:
    req = urllib.request.Request(url, headers={"User-Agent": "slipstream-fetch"})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    resp = urllib.request.urlopen(req, timeout=60)
    if offset and resp.status == 200:
        # Server ignored the range: discard the bytes we already have.
        left = offset
        while left:
            got = resp.read(min(left, CHUNK))
            if not got:
                break
            left -= len(got)
    return resp


def download(
    url: str,
    dest: Path,
    spec: FileSpec,
    opener: Opener | None = None,
    chunk_size: int = CHUNK,
) -> tuple[int, str]:
    """Stream url into dest via dest.part, resuming a partial file, then check size and sha256.

    An unpinned spec (trace file before its first fetch) is downloaded from scratch with no
    checks. Returns the observed (size, sha256)."""
    opener = opener or http_open
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    offset = 0
    if part.exists():
        if spec.pinned and part.stat().st_size <= spec.size:
            with open(part, "rb") as f:
                while block := f.read(chunk_size):
                    h.update(block)
                    offset += len(block)
        else:
            part.unlink()
    with opener(url, offset) as src, open(part, "ab" if offset else "wb") as out:
        while block := src.read(chunk_size):
            h.update(block)
            out.write(block)
            offset += len(block)
            if spec.pinned and offset > spec.size:
                break
    if not spec.pinned:
        os.replace(part, dest)
        return offset, h.hexdigest()
    if offset != spec.size:
        part.unlink(missing_ok=True)
        raise FetchError(f"{dest.name}: size {offset} != expected {spec.size}")
    if h.hexdigest() != spec.sha256:
        part.unlink(missing_ok=True)
        raise FetchError(f"{dest.name}: sha256 {h.hexdigest()} != expected {spec.sha256}")
    os.replace(part, dest)
    return offset, spec.sha256


def fetch_artifact(
    art: Artifact,
    root: Path,
    opener: Opener | None = None,
    log: Callable[[str], None] = lambda s: None,
) -> FetchResult:
    base = artifact_dir(art, root)
    result = FetchResult(art)
    for spec in art.files:
        dest = _safe_join(base, spec.path)
        if not spec.pinned:
            log(f"  {art.name}/{spec.path}: not pinned yet, downloading to pin on first fetch")
            dest.unlink(missing_ok=True)
            size, sha = download(file_url(art, spec.path), dest, spec, opener=opener)
            result.pinned.append(FileSpec(spec.path, size, sha, url=spec.url))
            result.downloaded += 1
            result.bytes += size
            continue
        status = verify_file(dest, spec)
        if status == "ok":
            result.reused += 1
        else:
            if status != "missing":
                log(f"  {art.name}/{spec.path}: {status}, downloading again")
                dest.unlink()
            else:
                log(f"  {art.name}/{spec.path}: downloading {spec.size / 1e6:.1f} MB")
            download(file_url(art, spec.path), dest, spec, opener=opener)
            result.downloaded += 1
        result.bytes += spec.size
    return result


def pin_manifest(path: Path, pins: list[FileSpec]) -> None:
    """Write first-fetch sizes and sha256s into the manifest text, then check it still parses.

    Each pin replaces the one-line inline table `{ path = "...", url = "..." }` of its file,
    matched by url, which must appear exactly once."""
    text = path.read_text()
    for p in pins:
        pat = re.compile(r'\{ path = "[^"]*", url = "' + re.escape(p.url) + r'" \}')
        if len(pat.findall(text)) != 1:
            raise FetchError(f"{p.url}: unpinned manifest entry must appear exactly once")
        entry = (
            f'{{ path = "{p.path}", url = "{p.url}", size = {p.size}, '
            f'sha256 = "{p.sha256}", source = "first-fetch" }}'
        )
        text = pat.sub(lambda _m, e=entry: e, text)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    load_manifest(tmp)
    os.replace(tmp, path)


def compare_beyond_head(a: Path, b: Path, head: int = 2) -> dict:
    """Line counts of two text files, whether their first `head` lines are equal, and whether
    they differ anywhere after those lines. Reads both files whole (the traces are a few MB)."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        la, lb = fa.readlines(), fb.readlines()
    return {
        "lines": [len(la), len(lb)],
        "head_equal": la[:head] == lb[:head],
        "differ_beyond_head": la[head:] != lb[head:],
    }
