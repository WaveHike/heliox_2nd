import json
import tarfile
from pathlib import Path
from .storage import file_hash, fingerprint, read, snapshot


def read_seal(path):
    return {line[66:]: line[:64] for line in path.read_text().splitlines()}


def write_seal(path, hashes):
    if any("\n" in name or "\\" in name for name in hashes):
        raise ValueError("unsupported result filename in checksum list")
    path.write_text("".join(sha + "  " + name + "\n" for name, sha in hashes.items()))


def inventory(d):
    result = {}
    for path in sorted(d.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in archive: " + str(path))
        key = path.relative_to(d).as_posix()
        if key.split("/")[0] == "source" or key in (
            "provenance/artifact_hashes.sha256",
            "provenance/provenance_verification.json",
            ".lock",
        ):
            continue
        if path.is_file():
            result[key] = file_hash(path)
    return result


def lines(path):
    return (
        [json.loads(row) for row in path.read_bytes().splitlines()]
        if path.exists()
        else []
    )


def verify(d, sealed=True):
    errors = []
    unknown = []
    p = d / "provenance"
    try:
        m = snapshot(p)
        state = read(p / "execution.json")
        spec = read(p / "spec.json")
        if (
            state["execution_id"] != d.name
            or state["result_version"] != d.parent.name
            or fingerprint(spec) != state["config_sha256"]
        ):
            errors.append("execution/config identity")
        if state.get("extended") != m["extended"]:
            errors.append("execution source identity")
        if not spec.get("benchmark"):
            cfg = {
                k: v
                for k, v in spec.items()
                if k not in ("result_version", "parent_execution_id", "root")
            }
            if fingerprint([cfg, m["extended"]]) != state["experiment_id"]:
                errors.append("experiment identity")
        if sealed:
            if inventory(d) != read_seal(p / "artifact_hashes.sha256"):
                errors.append("sealed artifact set or digest changed")
        root = d / "source"
        actual = {
            k.relative_to(root).as_posix(): file_hash(k)
            for k in root.rglob("*")
            if k.is_file()
        }
        if actual != {k: v["sha256"] for k, v in m["files"].items()} or any(
            k.is_symlink() for k in root.rglob("*")
        ):
            errors.append("restored source differs")
        env = read(p / "environment.json")
        libs = [Path(i).resolve() for i in env["library_roots"]]
        processes = [read(f) for f in (p / "processes").glob("*.json")]
        pids = set()
        for proc in processes:
            if "end" not in proc:
                unknown.append("unfinished interpreter " + str(proc["pid"]))
                continue
            pids.add(proc["pid"])
            if proc["execution_id"] != d.name or proc["modules"].get(
                "provenance.observe"
            ) != str(root / "provenance/observe.py"):
                errors.append("process bootstrap identity")
            expected_children = sum(c["python"] for c in proc.get("children", []))
            if expected_children > sum(c["parent"] == proc["pid"] for c in processes):
                unknown.append("Python child missing bootstrap evidence")
            for call in proc.get("children", []):
                if call["python"] and (call["disabled"] or not call["inherited"]):
                    unknown.append("uninstrumented Python child")
                elif not call["python"] and call["program"] not in (
                    "uname",
                    "nvidia-smi",
                    "ldconfig",
                    "/sbin/ldconfig",
                ):
                    unknown.append("unobserved native child " + call["program"])
            paths = set(proc["modules"].values()) | set(proc["executed"])
            for name in paths:
                path = Path(name)
                if name.startswith("<"):
                    continue
                if not path.is_absolute():
                    path = Path(proc["cwd"]) / path
                path = path.resolve()
                if root in path.parents and path.relative_to(root).as_posix() in actual:
                    continue
                if any(lib in path.parents for lib in libs):
                    continue
                errors.append("unarchived executed code: " + str(path))
        if state.get("child_pid") not in pids:
            unknown.append("entry process has no complete Python origin record")
        unknown.extend(
            "declared dependency gap: " + s for s in spec.get("dependency_gaps", [])
        )
        if spec.get("shell"):
            unknown.append("shell and native descendant coverage is partial")
        if spec.get("benchmark"):
            ref = read(p / "benchmark_result.json")
            sub = (d / ref["path"]).resolve()
            if (d / "outputs") not in sub.parents:
                raise ValueError("benchmark result escaped")
            summary = read(sub / "summary.json")
            if (
                summary["source_sha256"] != m["legacy"]
                or summary["experiment_id"] != state["experiment_id"]
            ):
                errors.append("benchmark identity")
            identity = fingerprint(
                [
                    summary[k]
                    for k in (
                        "manifest_sha256",
                        "config_sha256",
                        "environment_sha256",
                        "source_sha256",
                    )
                ]
            )
            if identity != summary["experiment_id"]:
                errors.append("runner experiment_id calculation")
            workers = [
                read(sub / ("run_%02d" % i) / "worker_state.json")["pid"]
                for i in (1, 2, 3)
            ]
            if len(set(workers)) != 3 or not set(workers) <= pids:
                errors.append("missing independent worker origin evidence")
        assets = lines(p / "assets.jsonl")
        seen = set(spec.get("parent_asset_ids", []))
        for a in assets:
            if (
                a["asset_id"] in seen
                or a["execution_id"] != d.name
                or set(a["parents"]) - seen
            ):
                errors.append("asset lineage " + a["asset_id"])
            seen.add(a["asset_id"])
            if a["sha256"]:
                path = Path(a["location"])
                if not path.exists():
                    unknown.append("unavailable asset " + str(path))
                elif file_hash(path) != a["sha256"]:
                    errors.append("asset changed: " + str(path))
            else:
                unknown.append("reference only: " + a["location"])
        lineage = read(p / "lineage.json")
        edges = [
            dict(parent=parent, child=a["asset_id"])
            for a in assets
            for parent in a["parents"]
        ]
        if (
            lineage["execution_id"] != d.name
            or lineage["parent_execution_id"] != state.get("parent_execution_id")
            or lineage["asset_edges"] != edges
        ):
            errors.append("lineage index differs")
        parent = spec.get("parent_archive")
        if parent:
            parent_path = Path(parent) / "provenance"
            if not parent_path.is_dir():
                unknown.append("parent archive unavailable")
            else:
                parent_state = read(parent_path / "execution.json")
                parent_ids = {
                    r["asset_id"] for r in lines(parent_path / "assets.jsonl")
                }
                if (
                    parent_state["execution_id"] != state.get("parent_execution_id")
                    or set(spec.get("parent_asset_ids", [])) - parent_ids
                ):
                    errors.append("parent execution or asset mismatch")
        elif state.get("parent_execution_id") or spec.get("parent_asset_ids"):
            unknown.append("parent reference has no parent_archive")
        if state.get("parent_execution_id") == d.name:
            errors.append("execution lineage cycle")
        if state.get("status") != "completed":
            unknown.append("execution " + state["status"])
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        EOFError,
        tarfile.TarError,
    ) as exc:
        errors.append(str(exc))
    return dict(
        status="failed" if errors else "unverified" if unknown else "passed",
        errors=sorted(set(errors)),
        unverified=sorted(set(unknown)),
    )
