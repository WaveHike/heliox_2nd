import hashlib
import io
import json
import os
import re
import stat
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    return digest(
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with tempfile.NamedTemporaryFile(
        dir=str(path.parent), delete=False, mode="w", encoding="utf8"
    ) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
    os.replace(stream.name, path)


def read(path):
    return json.loads(path.read_bytes())


def relative(name):
    p = Path(name)
    if (
        not p.parts
        or p.is_absolute()
        or ".." in p.parts
        or p.as_posix() != name
        or "\\" in name
    ):
        raise ValueError("unsafe path: " + name)
    return p


def safe_text(data):
    # Reject recognizable literal secrets, including deleted lines in patches.
    if re.search(
        rb'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})|(?:password|api[_-]?key|access[_-]?token|secret[_-]?key)["\x27]?\s*[:=]\s*["\x27][^"\x27\s]{4,}["\x27]',
        data,
        re.I,
    ):
        raise ValueError("possible literal credential in declared input")
    data.decode("utf8")


def public_config(value):
    """Reject credential-bearing keys, command options and authenticated URIs."""
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                re.fullmatch(
                    r"(?:api[_-]?key|access[_-]?token|token|password|secret|authorization|private[_-]?key)",
                    key,
                    re.I,
                )
                and item
            ):
                raise ValueError("credential-bearing field is not archival metadata")
            public_config(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            public_config(item)
    elif isinstance(value, str):
        if re.search(
            r"://[^/\s]+@|[?&](?:token|signature|password)=|^--(?:password|token|api-key)(?:=|$)",
            value,
            re.I,
        ):
            raise ValueError("credential-bearing argument or URL")


def guarded(path):
    if path.absolute() != path.resolve() or any(
        part in (".git", ".ssh", "__pycache__", ".aws") or part.startswith(".env")
        for part in path.parts
    ):
        raise ValueError("symlink or excluded path: " + str(path))


def capture(folder, root, spec, before_capture=None):
    mapping = {}
    if "provenance" in spec.get("dependencies", {}):
        raise ValueError("reserved dependency path")

    def add(path, name, role):
        guarded(path)
        relative(name)
        if name in mapping:
            if mapping[name][0] != path:
                raise ValueError("archive name collision: " + name)
            return
        if path.suffix not in (
            ".py",
            ".sh",
            ".yaml",
            ".yml",
            ".json",
            ".jsonl",
            ".toml",
            ".ini",
            ".cfg",
            ".txt",
            ".sha256",
        ) or re.search(r"credential|password|secret|token\.json", path.name, re.I):
            raise ValueError("undeclared source format or sensitive name: " + str(path))
        mapping[name] = (path, role)

    for pattern in spec["sources"]:
        relative(pattern)
        paths = sorted(root.glob(pattern))
        if not paths:
            raise ValueError("unmatched source: " + pattern)
        for p in paths:
            add(p, p.relative_to(root).as_posix(), "project")
    for name, path in spec.get("dependencies", {}).items():
        add(Path(path).absolute(), name, "explicit_dependency")
    for p in Path(__file__).resolve().parent.glob("*.py"):
        add(p, "provenance/" + p.name, "infrastructure")
    add(
        Path(__file__).resolve().with_name("sitecustomize.py"),
        "sitecustomize.py",
        "bootstrap",
    )
    if before_capture:
        before_capture({k: {"origin": str(v[0])} for k, v in mapping.items()})
    files = {}
    with tarfile.open(folder / "source_snapshot.tar.xz", "x:xz") as tar:
        for name, (path, role) in sorted(mapping.items()):
            before = path.stat()
            if not stat.S_ISREG(before.st_mode) or before.st_size > 16 * 1024**2:
                raise ValueError("expected small regular source: " + name)
            data = path.read_bytes()
            after = path.stat()
            if before.st_size != after.st_size or file_hash(path) != digest(data):
                raise ValueError("source changed during capture: " + name)
            if (
                before.st_ino,
                before.st_mtime_ns,
                before.st_ctime_ns,
                before.st_size,
            ) != (after.st_ino, after.st_mtime_ns, after.st_ctime_ns, len(data)):
                raise ValueError("source changed during capture: " + name)
            safe_text(data)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            files[name] = dict(
                sha256=digest(data), size=len(data), role=role, origin=str(path)
            )
    hashes = {k: v["sha256"] for k, v in files.items()}
    manifest = dict(
        schema_version=1,
        algorithm="sha256/default-json-v1",
        root=str(root),
        files=files,
        extended=fingerprint(hashes),
        archive=file_hash(folder / "source_snapshot.tar.xz"),
    )
    if spec.get("benchmark"):
        from .benchmark_bridge import legacy

        manifest["legacy"] = legacy(root, hashes)
    save(folder / "source_manifest.json", manifest)
    return manifest


def snapshot(folder, dest=None):
    m = read(folder / "source_manifest.json")
    archive = folder / "source_snapshot.tar.xz"
    if file_hash(archive) != m["archive"]:
        raise ValueError("archive digest")
    hashes = {}
    if dest is not None:
        guarded(dest)
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tarfile.open(archive, "r:xz") as tar:
        for entry in tar:
            path = relative(entry.name)
            if (
                not entry.isfile()
                or entry.name in hashes
                or entry.size != m["files"][entry.name]["size"]
            ):
                raise ValueError("invalid archive member")
            data = tar.extractfile(entry).read()
            hashes[entry.name] = digest(data)
            if hashes[entry.name] != m["files"][entry.name]["sha256"]:
                raise ValueError("source digest: " + entry.name)
            if dest is not None:
                target = dest / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
                target.chmod(0o444)
    if set(hashes) != set(m["files"]) or fingerprint(hashes) != m["extended"]:
        raise ValueError("extended digest")
    if "legacy" in m:
        old = {
            k: v
            for k, v in hashes.items()
            if (k.startswith("benchmark/") and k.endswith(".py"))
            or k == "config/metrics.py"
        }
        if fingerprint(old) != m["legacy"]:
            raise ValueError("legacy digest")
    return m
