"""Public API for trusted experiment programs."""
import fcntl
import json
import os
import uuid
from pathlib import Path
from .storage import file_hash, now, read, safe_text, public_config


def directory():
    return Path(os.environ["PROVENANCE_EXECUTION"])


def append(name, record):
    public_config(record)
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
    safe_text(payload)
    with (directory() / "provenance" / name).open("ab") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(payload + b"\n")
        f.flush()


def event(kind, **metadata):
    append(
        "events.jsonl",
        dict(
            time=now(),
            kind=kind,
            pid=os.getpid(),
            metadata=metadata,
            execution_id=directory().name,
        ),
    )


def asset(
    asset_type,
    role,
    location,
    parents=(),
    version=None,
    source=None,
    metadata=None,
    config=None,
    expected_sha256=None,
    verify=True,
):
    if role not in ("input", "output", "intermediate", "external"):
        raise ValueError(role)
    path = Path(location)
    local = "://" not in str(location)
    if local:
        path = path.resolve()
    sha = file_hash(path) if local and verify and path.is_file() else None
    if expected_sha256 and sha and sha != expected_sha256:
        raise ValueError("asset digest mismatch")
    aid = uuid.uuid4().hex
    append(
        "assets.jsonl",
        dict(
            asset_id=aid,
            asset_type=asset_type,
            asset_role=role,
            location=str(path) if local else str(location),
            sha256=sha,
            expected_sha256=expected_sha256,
            size=path.stat().st_size if sha else None,
            integrity="verified" if sha else "reference_only",
            execution_id=directory().name,
            experiment_id=read(directory() / "provenance/execution.json")[
                "experiment_id"
            ],
            parents=list(parents),
            version=version,
            source=source,
            registered_at=now(),
            metadata=metadata or {},
            config=config or {},
        ),
    )
    return aid


def lineage(folder, state, spec):
    """Materialize experiment and asset edges; the JSONL registry remains authoritative."""
    from .storage import save

    assets = (
        [json.loads(r) for r in (folder / "assets.jsonl").read_bytes().splitlines()]
        if (folder / "assets.jsonl").exists()
        else []
    )
    edges = [
        dict(parent=a, child=row["asset_id"]) for row in assets for a in row["parents"]
    ]
    value = dict(
        execution_id=state["execution_id"],
        parent_execution_id=state["parent_execution_id"],
        external_parents=spec.get("parent_asset_ids", []),
        asset_edges=edges,
        inputs=[
            a["asset_id"] for a in assets if a["asset_role"] in ("external", "input")
        ],
        products=[
            a["asset_id"]
            for a in assets
            if a["asset_role"] in ("output", "intermediate")
        ],
    )
    save(folder / "lineage.json", value)
